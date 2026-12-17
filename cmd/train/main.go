// Command train teaches a policy network to play ○× (tic-tac-toe) by
// REINFORCE self-play — no dataset, no labels, no TensorFlow, no C. The
// network starts as random noise, plays hundreds of thousands of games
// against itself, and learns from nothing but the final reward of each game:
// +1 for the winner's moves, -1 for the loser's, +0.5 for a draw (the best
// either side can force in this game), discounted towards the opening so the
// blame for a result falls mostly on the moves near the end. The result is
// written as a TensorFlow Lite flatbuffer.
//
// Both sides are played by the same network, which sees every position from
// the point of view of the player to move. An exponential moving average of
// each side's return is used as the REINFORCE baseline, and an entropy bonus
// keeps the policy exploring — without it, self-play settles into a brittle
// attacking equilibrium that perfect play refutes. Progress is measured the
// only way that matters for tic-tac-toe: against a uniformly random player
// (win a lot) and against perfect minimax play (never lose).
package main

import (
	"encoding/binary"
	"flag"
	"fmt"
	"log"
	"math"
	"math/rand"
	"os"
	"time"

	flatbuffers "github.com/google/flatbuffers/go"

	"github.com/mattn/go-marubatsu-litert/marubatsu"
)

const (
	inputs  = marubatsu.Dim
	hidden  = 64
	outputs = 9

	// Adam (Keras defaults)
	lr      = 0.001
	beta1   = 0.9
	beta2   = 0.999
	epsilon = 1e-7
)

// dense is a fully connected layer with Adam optimizer state.
// w is row-major [in][out].
type dense struct {
	in, out        int
	w, b           []float64
	mw, vw, mb, vb []float64
}

func newDense(in, out int, r *rand.Rand) *dense {
	d := &dense{
		in: in, out: out,
		w: make([]float64, in*out), b: make([]float64, out),
		mw: make([]float64, in*out), vw: make([]float64, in*out),
		mb: make([]float64, out), vb: make([]float64, out),
	}
	// glorot_uniform (Keras Dense default)
	limit := math.Sqrt(6.0 / float64(in+out))
	for i := range d.w {
		d.w[i] = (r.Float64()*2 - 1) * limit
	}
	return d
}

// apply performs one Adam update from accumulated gradients, using the
// Keras 3 formulation (bias corrections folded into the learning rate,
// epsilon added to the uncorrected sqrt(v)).
func (d *dense) apply(gw, gb []float64, t int) {
	alpha := lr * math.Sqrt(1-math.Pow(beta2, float64(t))) / (1 - math.Pow(beta1, float64(t)))
	adam := func(w, m, v, g []float64) {
		for i, gi := range g {
			m[i] = beta1*m[i] + (1-beta1)*gi
			v[i] = beta2*v[i] + (1-beta2)*gi*gi
			w[i] -= alpha * m[i] / (math.Sqrt(v[i]) + epsilon)
		}
	}
	adam(d.w, d.mw, d.vw, gw)
	adam(d.b, d.mb, d.vb, gb)
}

// policy is the network with scratch buffers and gradient accumulators.
type policy struct {
	l1, l2   *dense
	h        [hidden]float64
	logits   [outputs]float64
	p        [outputs]float64
	gw1, gb1 []float64
	gw2, gb2 []float64
}

func newPolicy(r *rand.Rand) *policy {
	return &policy{
		l1:  newDense(inputs, hidden, r),
		l2:  newDense(hidden, outputs, r),
		gw1: make([]float64, inputs*hidden), gb1: make([]float64, hidden),
		gw2: make([]float64, hidden*outputs), gb2: make([]float64, outputs),
	}
}

// forward fills p with move probabilities over the legal moves only;
// illegal cells get probability 0.
func (n *policy) forward(x [inputs]float64, legal []int) {
	copy(n.h[:], n.l1.b)
	for i, v := range x {
		if v == 0 {
			continue
		}
		w := n.l1.w[i*hidden : (i+1)*hidden]
		for j := range n.h {
			n.h[j] += v * w[j]
		}
	}
	for j := range n.h {
		n.h[j] = math.Tanh(n.h[j])
	}
	copy(n.logits[:], n.l2.b)
	for j, hj := range n.h {
		w := n.l2.w[j*outputs : (j+1)*outputs]
		for k := range n.logits {
			n.logits[k] += hj * w[k]
		}
	}
	maxv := math.Inf(-1)
	for _, m := range legal {
		maxv = max(maxv, n.logits[m])
	}
	var sum float64
	clear(n.p[:])
	for _, m := range legal {
		n.p[m] = math.Exp(n.logits[m] - maxv)
		sum += n.p[m]
	}
	for _, m := range legal {
		n.p[m] /= sum
	}
}

// reinforce accumulates the policy gradient for one recorded move: the
// advantage-weighted crossentropy gradient plus an entropy bonus.
func (n *policy) reinforce(x [inputs]float64, legal []int, action int, advantage, entropy float64) {
	n.forward(x, legal)

	var h float64 // policy entropy at this position
	for _, m := range legal {
		if n.p[m] > 0 {
			h -= n.p[m] * math.Log(n.p[m])
		}
	}
	var dlogits [outputs]float64
	for _, m := range legal {
		d := advantage * n.p[m]
		if m == action {
			d -= advantage
		}
		if n.p[m] > 0 {
			d += entropy * n.p[m] * (math.Log(n.p[m]) + h)
		}
		dlogits[m] = d
		n.gb2[m] += d
	}

	var dh [hidden]float64
	for j, hj := range n.h {
		w := n.l2.w[j*outputs : (j+1)*outputs]
		gw := n.gw2[j*outputs : (j+1)*outputs]
		var s float64
		for k, d := range dlogits {
			gw[k] += hj * d
			s += w[k] * d
		}
		dh[j] = s * (1 - hj*hj)
		n.gb1[j] += dh[j]
	}
	for i, v := range x {
		if v == 0 {
			continue
		}
		gw := n.gw1[i*hidden : (i+1)*hidden]
		for j, d := range dh {
			gw[j] += v * d
		}
	}
}

// sample draws a move from p over the legal moves.
func (n *policy) sample(legal []int, r *rand.Rand) int {
	u := r.Float64()
	var acc float64
	for _, m := range legal {
		acc += n.p[m]
		if u < acc {
			return m
		}
	}
	return legal[len(legal)-1]
}

// greedy returns the most probable legal move.
func (n *policy) greedy(legal []int) int {
	best := legal[0]
	for _, m := range legal[1:] {
		if n.p[m] > n.p[best] {
			best = m
		}
	}
	return best
}

// move is one recorded self-play decision.
type move struct {
	x      [inputs]float64
	legal  []int
	action int
	player int8
}

// selfPlay plays one game with sampled moves and returns the trajectory and
// the winner (Empty for a draw).
func selfPlay(n *policy, r *rand.Rand) ([]move, int8) {
	var b marubatsu.Board
	player := int8(marubatsu.Maru)
	var moves []move
	for {
		legal := b.Legal()
		x := encode(b, player)
		n.forward(x, legal)
		a := n.sample(legal, r)
		moves = append(moves, move{x: x, legal: legal, action: a, player: player})
		b[a] = player
		if w := b.Winner(); w != marubatsu.Empty {
			return moves, w
		}
		if b.Full() {
			return moves, marubatsu.Empty
		}
		player = marubatsu.Other(player)
	}
}

func encode(b marubatsu.Board, player int8) [inputs]float64 {
	enc := b.Encode(player)
	var x [inputs]float64
	for i, v := range enc {
		x[i] = float64(v)
	}
	return x
}

// playout plays one greedy-policy game against an opponent function and
// returns the winner.
func playout(n *policy, opponent func(marubatsu.Board, int8) int, policySide int8) int8 {
	var b marubatsu.Board
	player := int8(marubatsu.Maru)
	for {
		var a int
		if player == policySide {
			legal := b.Legal()
			n.forward(encode(b, player), legal)
			a = n.greedy(legal)
		} else {
			a = opponent(b, player)
		}
		b[a] = player
		if w := b.Winner(); w != marubatsu.Empty {
			return w
		}
		if b.Full() {
			return marubatsu.Empty
		}
		player = marubatsu.Other(player)
	}
}

// score plays games with the policy on each side in turn and returns
// win/draw/loss counts from the policy's point of view.
func score(n *policy, opponent func(marubatsu.Board, int8) int, games int) (win, draw, loss int) {
	for i := 0; i < games; i++ {
		side := int8(marubatsu.Maru)
		if i%2 == 1 {
			side = marubatsu.Batsu
		}
		switch playout(n, opponent, side) {
		case side:
			win++
		case marubatsu.Empty:
			draw++
		default:
			loss++
		}
	}
	return
}

func main() {
	output := flag.String("o", "marubatsu_model.tflite", "output model file")
	updates := flag.Int("updates", 20000, "policy gradient updates")
	games := flag.Int("games", 32, "self-play games per update")
	entropy := flag.Float64("entropy", 0.1, "entropy bonus weight")
	drawR := flag.Float64("draw", 0.5, "reward for a draw")
	gamma := flag.Float64("gamma", 0.95, "per-move discount from the end of the game")
	seed := flag.Int64("seed", 1, "random seed")
	flag.Parse()

	fmt.Printf("model: dense(%d->%d) tanh, dense(%d->%d) softmax, %d params\n",
		inputs, hidden, hidden, outputs,
		inputs*hidden+hidden+hidden*outputs+outputs)
	fmt.Printf("self-play: %d updates x %d games, no dataset anywhere\n", *updates, *games)

	r := rand.New(rand.NewSource(*seed))
	evalR := rand.New(rand.NewSource(*seed + 1))
	n := newPolicy(r)
	random := func(b marubatsu.Board, player int8) int {
		legal := b.Legal()
		return legal[evalR.Intn(len(legal))]
	}
	perfect := func(b marubatsu.Board, player int8) int {
		return marubatsu.Perfect(b, player, evalR)
	}

	// EMA baselines of the return, one per side: ○ moves first and wins
	// more often, so the sides' expected returns differ.
	var baseline [3]float64
	started := time.Now()
	for t := 1; t <= *updates; t++ {
		clear(n.gw1)
		clear(n.gb1)
		clear(n.gw2)
		clear(n.gb2)
		invN := 1 / float64(*games)
		for g := 0; g < *games; g++ {
			moves, winner := selfPlay(n, r)
			for i, m := range moves {
				// a draw is worth something (tic-tac-toe is a draw under
				// perfect play), and moves near the end of the game carry
				// more responsibility for the result than the opening
				ret := *drawR
				if winner == m.player {
					ret = 1
				} else if winner != marubatsu.Empty {
					ret = -1
				}
				ret *= math.Pow(*gamma, float64(len(moves)-1-i))
				baseline[m.player] += (ret - baseline[m.player]) * 0.001
				n.reinforce(m.x, m.legal, m.action, (ret-baseline[m.player])*invN, *entropy*invN)
			}
		}
		n.l2.apply(n.gw2, n.gb2, t)
		n.l1.apply(n.gw1, n.gb1, t)

		if t%(*updates/8) == 0 {
			w, d, l := score(n, random, 1000)
			pw, pd, pl := score(n, perfect, 200)
			fmt.Printf("update %4d: vs random %d-%d-%d, vs perfect %d-%d-%d (win-draw-loss)\n",
				t, w, d, l, pw, pd, pl)
		}
	}
	fmt.Printf("training took %v (%d games)\n",
		time.Since(started).Round(time.Millisecond), *updates**games)

	w, d, l := score(n, random, 10000)
	fmt.Printf("final vs random : %d-%d-%d (%.1f%% wins)\n", w, d, l, float64(w)/100)
	pw, pd, pl := score(n, perfect, 2000)
	fmt.Printf("final vs perfect: %d-%d-%d (%d losses)\n", pw, pd, pl, pl)

	if err := os.WriteFile(*output, buildTFLite(n.l1, n.l2), 0644); err != nil {
		log.Fatal(err)
	}
	fmt.Println("wrote " + *output)
}

// TFLite flatbuffer schema constants (tensorflow/lite/schema/schema.fbs).
const (
	opFullyConnected = 9
	opSoftmax        = 25
	opTanh           = 28

	optionsFullyConnected = 8 // BuiltinOptions union member index
	optionsSoftmax        = 9
)

func floatBytes(v []float64) []byte {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(float32(x)))
	}
	return b
}

// transposed returns d.w as a TFLite fully-connected filter: [out][in] row-major.
func (d *dense) transposed() []float64 {
	t := make([]float64, len(d.w))
	for i := 0; i < d.in; i++ {
		for j := 0; j < d.out; j++ {
			t[j*d.in+i] = d.w[i*d.out+j]
		}
	}
	return t
}

func fbIntVector(b *flatbuffers.Builder, vals []int32) flatbuffers.UOffsetT {
	b.StartVector(4, len(vals), 4)
	for i := len(vals) - 1; i >= 0; i-- {
		b.PrependInt32(vals[i])
	}
	return b.EndVector(len(vals))
}

func fbOffsetVector(b *flatbuffers.Builder, offs []flatbuffers.UOffsetT) flatbuffers.UOffsetT {
	b.StartVector(4, len(offs), 4)
	for i := len(offs) - 1; i >= 0; i-- {
		b.PrependUOffsetT(offs[i])
	}
	return b.EndVector(len(offs))
}

// fbBuffer builds a Buffer table. TFLite wants tensor data 16-byte aligned.
func fbBuffer(b *flatbuffers.Builder, data []byte) flatbuffers.UOffsetT {
	var off flatbuffers.UOffsetT
	if len(data) > 0 {
		b.Prep(16, len(data))
		off = b.CreateByteVector(data)
	}
	b.StartObject(1)
	if len(data) > 0 {
		b.PrependUOffsetTSlot(0, off, 0)
	}
	return b.EndObject()
}

// fbTensor builds a float32 Tensor table.
func fbTensor(b *flatbuffers.Builder, name string, shape []int32, buffer int32) flatbuffers.UOffsetT {
	nameOff := b.CreateString(name)
	shapeOff := fbIntVector(b, shape)
	b.StartObject(4)
	b.PrependUOffsetTSlot(0, shapeOff, 0)
	// slot 1 (type) omitted: FLOAT32 = 0 is the default
	b.PrependUint32Slot(2, uint32(buffer), 0)
	b.PrependUOffsetTSlot(3, nameOff, 0)
	return b.EndObject()
}

func fbOperatorCode(b *flatbuffers.Builder, code int32) flatbuffers.UOffsetT {
	b.StartObject(4)
	b.PrependInt8Slot(0, int8(code), 0) // deprecated_builtin_code
	b.PrependInt32Slot(3, code, 0)      // builtin_code
	return b.EndObject()
}

func fbOperator(b *flatbuffers.Builder, opcodeIndex uint32, inputs, outputs []int32, optionsType byte, options flatbuffers.UOffsetT) flatbuffers.UOffsetT {
	inOff := fbIntVector(b, inputs)
	outOff := fbIntVector(b, outputs)
	b.StartObject(5)
	b.PrependUint32Slot(0, opcodeIndex, 0)
	b.PrependUOffsetTSlot(1, inOff, 0)
	b.PrependUOffsetTSlot(2, outOff, 0)
	if optionsType != 0 {
		b.PrependByteSlot(3, optionsType, 0)
		b.PrependUOffsetTSlot(4, options, 0)
	}
	return b.EndObject()
}

func buildTFLite(l1, l2 *dense) []byte {
	b := flatbuffers.NewBuilder(16 * 1024)

	buffers := []flatbuffers.UOffsetT{
		fbBuffer(b, nil), // buffer 0 is the empty sentinel
		fbBuffer(b, floatBytes(l1.transposed())),
		fbBuffer(b, floatBytes(l1.b)),
		fbBuffer(b, floatBytes(l2.transposed())),
		fbBuffer(b, floatBytes(l2.b)),
	}

	tensors := []flatbuffers.UOffsetT{
		fbTensor(b, "input", []int32{1, inputs}, 0),
		fbTensor(b, "dense/kernel", []int32{hidden, inputs}, 1),
		fbTensor(b, "dense/bias", []int32{hidden}, 2),
		fbTensor(b, "dense/BiasAdd", []int32{1, hidden}, 0),
		fbTensor(b, "tanh", []int32{1, hidden}, 0),
		fbTensor(b, "dense_1/kernel", []int32{outputs, hidden}, 3),
		fbTensor(b, "dense_1/bias", []int32{outputs}, 4),
		fbTensor(b, "dense_1/BiasAdd", []int32{1, outputs}, 0),
		fbTensor(b, "output", []int32{1, outputs}, 0),
	}

	opcodes := []flatbuffers.UOffsetT{
		fbOperatorCode(b, opFullyConnected),
		fbOperatorCode(b, opTanh),
		fbOperatorCode(b, opSoftmax),
	}

	// FullyConnectedOptions: all fields default
	b.StartObject(4)
	fcOpts1 := b.EndObject()
	b.StartObject(4)
	fcOpts2 := b.EndObject()
	// SoftmaxOptions: beta = 1.0
	b.StartObject(1)
	b.PrependFloat32Slot(0, 1.0, 0.0)
	smOpts := b.EndObject()

	operators := []flatbuffers.UOffsetT{
		fbOperator(b, 0, []int32{0, 1, 2}, []int32{3}, optionsFullyConnected, fcOpts1),
		fbOperator(b, 1, []int32{3}, []int32{4}, 0, 0),
		fbOperator(b, 0, []int32{4, 5, 6}, []int32{7}, optionsFullyConnected, fcOpts2),
		fbOperator(b, 2, []int32{7}, []int32{8}, optionsSoftmax, smOpts),
	}

	subgraphName := b.CreateString("main")
	tensorsOff := fbOffsetVector(b, tensors)
	inputsOff := fbIntVector(b, []int32{0})
	outputsOff := fbIntVector(b, []int32{8})
	operatorsOff := fbOffsetVector(b, operators)
	b.StartObject(5)
	b.PrependUOffsetTSlot(0, tensorsOff, 0)
	b.PrependUOffsetTSlot(1, inputsOff, 0)
	b.PrependUOffsetTSlot(2, outputsOff, 0)
	b.PrependUOffsetTSlot(3, operatorsOff, 0)
	b.PrependUOffsetTSlot(4, subgraphName, 0)
	subgraph := b.EndObject()

	description := b.CreateString("Tic-tac-toe policy, trained by pure-Go self-play.")
	opcodesOff := fbOffsetVector(b, opcodes)
	subgraphsOff := fbOffsetVector(b, []flatbuffers.UOffsetT{subgraph})
	buffersOff := fbOffsetVector(b, buffers)
	b.StartObject(5)
	b.PrependUint32Slot(0, 3, 0) // schema version
	b.PrependUOffsetTSlot(1, opcodesOff, 0)
	b.PrependUOffsetTSlot(2, subgraphsOff, 0)
	b.PrependUOffsetTSlot(3, description, 0)
	b.PrependUOffsetTSlot(4, buffersOff, 0)
	model := b.EndObject()

	b.FinishWithFileIdentifier(model, []byte("TFL3"))
	return b.FinishedBytes()
}
