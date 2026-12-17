// Command go-marubatsu-litert plays ○× (tic-tac-toe) against you in the
// terminal, with the self-play-trained policy running on LiteRT.
//
// You are ○ and move first; pass -sente to let the model open the game.
// -demo shows the model playing itself, and -eval scores the LiteRT model
// against a random player and against perfect minimax play, which doubles as
// proof that the flatbuffer reproduces the trained policy.
package main

import (
	"bufio"
	"flag"
	"fmt"
	"log"
	"math/rand"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/mattn/go-litert"

	"github.com/mattn/go-marubatsu-litert/marubatsu"
)

// player holds the compiled model and its I/O buffers, created once and
// reused for every move.
type player struct {
	cm      *litert.CompiledModel
	inputs  []*litert.TensorBuffer
	outputs []*litert.TensorBuffer
}

// pick returns the model's move: the most probable legal cell.
func (p *player) pick(b marubatsu.Board, side int8) (int, float32) {
	x := b.Encode(side)
	if err := litert.Write(p.inputs[0], x[:]); err != nil {
		log.Fatal(err)
	}
	if err := p.cm.Run(0, p.inputs, p.outputs); err != nil {
		log.Fatal("cannot run model: ", err)
	}
	probs, err := litert.Read[float32](p.outputs[0])
	if err != nil {
		log.Fatal(err)
	}
	legal := b.Legal()
	best := legal[0]
	var sum float32
	for _, m := range legal {
		sum += probs[m]
		if probs[m] > probs[best] {
			best = m
		}
	}
	return best, probs[best] / sum // renormalized over the legal moves
}

func result(w int8, you int8) string {
	switch w {
	case marubatsu.Empty:
		return "引き分け"
	case you:
		return "あなたの勝ち!"
	}
	return "モデルの勝ち"
}

func main() {
	modelPath := flag.String("model", "marubatsu_model.tflite", "path to model file")
	sente := flag.Bool("sente", false, "let the model move first")
	demo := flag.Bool("demo", false, "watch the model play itself")
	eval := flag.Bool("eval", false, "score the model vs random and vs perfect play")
	flag.Parse()

	// Only errors: by default the runtime logs every accelerator it probes.
	env, err := litert.NewEnvironment(litert.WithMinLogSeverity(litert.LogError))
	if err != nil {
		log.Fatal(err)
	}
	defer env.Close()

	model, err := litert.NewModelFromFile(env, *modelPath)
	if err != nil {
		log.Fatal("cannot load model: ", err)
	}
	defer model.Close()

	// Run on the CPU through XNNPACK, LiteRT's default CPU kernels.
	options, err := litert.NewOptions()
	if err != nil {
		log.Fatal(err)
	}
	defer options.Close()
	if err := options.SetHardwareAccelerators(litert.AcceleratorCPU); err != nil {
		log.Fatal(err)
	}
	if err := options.SetCPUOptions(litert.CPUOptions{KernelMode: litert.CPUKernelModeDelegate}); err != nil {
		log.Fatal(err)
	}

	cm, err := litert.NewCompiledModel(env, model, options)
	if err != nil {
		log.Fatal("cannot compile model: ", err)
	}
	defer cm.Close()

	inputs, err := cm.CreateInputBuffers(0)
	if err != nil {
		log.Fatal(err)
	}
	outputs, err := cm.CreateOutputBuffers(0)
	if err != nil {
		log.Fatal(err)
	}
	p := &player{cm: cm, inputs: inputs, outputs: outputs}

	if *eval {
		r := rand.New(rand.NewSource(1))
		run := func(name string, opponent func(marubatsu.Board, int8) int, games int) {
			win, draw, loss := 0, 0, 0
			for i := 0; i < games; i++ {
				side := int8(marubatsu.Maru)
				if i%2 == 1 {
					side = marubatsu.Batsu
				}
				var b marubatsu.Board
				turn := int8(marubatsu.Maru)
				for {
					var a int
					if turn == side {
						a, _ = p.pick(b, turn)
					} else {
						a = opponent(b, turn)
					}
					b[a] = turn
					if w := b.Winner(); w != marubatsu.Empty {
						if w == side {
							win++
						} else {
							loss++
						}
						break
					}
					if b.Full() {
						draw++
						break
					}
					turn = marubatsu.Other(turn)
				}
			}
			fmt.Printf("vs %s: %d-%d-%d (win-draw-loss over %d games)\n", name, win, draw, loss, games)
		}
		run("random ", func(b marubatsu.Board, _ int8) int {
			legal := b.Legal()
			return legal[r.Intn(len(legal))]
		}, 10000)
		run("perfect", func(b marubatsu.Board, player int8) int {
			return marubatsu.Perfect(b, player, r)
		}, 2000)
		return
	}

	if *demo {
		var b marubatsu.Board
		turn := int8(marubatsu.Maru)
		for {
			a, conf := p.pick(b, turn)
			b[a] = turn
			fmt.Printf("%s は %d に (%.1f%%)\n%s\n",
				map[int8]string{marubatsu.Maru: "o", marubatsu.Batsu: "x"}[turn], a+1, conf*100, b.Render())
			if w := b.Winner(); w != marubatsu.Empty || b.Full() {
				if w == marubatsu.Empty {
					fmt.Println("引き分け")
				}
				return
			}
			turn = marubatsu.Other(turn)
		}
	}

	you, ai := int8(marubatsu.Maru), int8(marubatsu.Batsu)
	if *sente {
		you, ai = ai, you
	}
	var b marubatsu.Board
	turn := int8(marubatsu.Maru)
	sc := bufio.NewScanner(os.Stdin)
	fmt.Printf("あなたは %s です。マスは 1-9 で指定してください。\n%s\n",
		map[int8]string{marubatsu.Maru: "o", marubatsu.Batsu: "x"}[you], b.Render())
	for {
		if turn == you {
			fmt.Print("> ")
			if !sc.Scan() {
				return
			}
			v, err := strconv.Atoi(strings.TrimSpace(sc.Text()))
			if err != nil || v < 1 || v > 9 || b[v-1] != marubatsu.Empty {
				fmt.Println("1-9 の空きマスを指定してください")
				continue
			}
			b[v-1] = you
		} else {
			time.Sleep(300 * time.Millisecond)
			a, conf := p.pick(b, ai)
			b[a] = ai
			fmt.Printf("モデルは %d に (%.1f%%)\n", a+1, conf*100)
		}
		fmt.Println(b.Render())
		if w := b.Winner(); w != marubatsu.Empty {
			fmt.Println(result(w, you))
			return
		}
		if b.Full() {
			fmt.Println(result(marubatsu.Empty, you))
			return
		}
		turn = marubatsu.Other(turn)
	}
}
