# go-marubatsu-litert

○× (tic-tac-toe) learned by reinforcement, in Go only — then play against it
in your terminal.

A sibling project of
[go-fizzbuzz-litert](https://github.com/mattn/go-fizzbuzz-litert),
[go-kani-litert](https://github.com/mattn/go-kani-litert),
[go-iris-litert](https://github.com/mattn/go-iris-litert),
[go-sazae-litert](https://github.com/mattn/go-sazae-litert),
[go-bungo-litert](https://github.com/mattn/go-bungo-litert),
[go-kuzushiji-litert](https://github.com/mattn/go-kuzushiji-litert) and
[go-mnist-litert](https://github.com/mattn/go-mnist-litert) — but where
every one of those learned from a dataset, this one has none. The policy
network starts as random noise, plays 640,000 games against itself, and
learns from nothing but the final reward of each game (REINFORCE, hand
written in Go — no Python, no TensorFlow). The `.tflite` flatbuffer is
generated directly from Go and run with
[go-litert](https://github.com/mattn/go-litert) (LiteRT, the successor of
TensorFlow Lite) without cgo.

## How it works

1. The policy is dense(27→64) tanh, dense(64→9) softmax — 2,377 parameters.
   Each cell of the board is one-hot encoded as empty / mine / theirs from
   the point of view of the player to move, so one network plays both sides.
2. `cmd/train` samples moves from the policy, plays a batch of games, and
   nudges every chosen move by advantage-weighted policy gradients: +1 for
   the winner's moves, -1 for the loser's, +0.5 for a draw, discounted
   towards the opening. An entropy bonus keeps the policy exploring — the
   interesting failure mode of self-play is settling into a brittle
   attacking equilibrium that a perfect opponent refutes, and the entropy
   weight is what prevents it.
3. Progress is scored the only way that matters for tic-tac-toe: against a
   random player (win a lot) and against perfect minimax play (never lose).
4. The command plays against you in the terminal with the trained policy
   running on go-litert on the CPU (XNNPACK).

```
$ go run ./cmd/train
model: dense(27->64) tanh, dense(64->9) softmax, 2377 params
self-play: 20000 updates x 32 games, no dataset anywhere
...
training took 51.355s (640000 games)
final vs random : 8166-1834-0 (81.7% wins)
final vs perfect: 0-2000-0 (0 losses)
wrote marubatsu_model.tflite

$ go run . -eval
vs random : 8083-1917-0 (win-draw-loss over 10000 games)
vs perfect: 0-2000-0 (win-draw-loss over 2000 games)
```

Zero losses in 12,000 games — including 2,000 against minimax. Tic-tac-toe
is a draw under perfect play, so "never loses, wins 82% against random" is
the theoretical ceiling for a safe policy, reached from random noise in 51
seconds without ever being told the rules of a fork or even that the center
is a good square.

## Usage

Requires the LiteRT runtime library `libLiteRt.so` at run time (see
[go-litert](https://github.com/mattn/go-litert#installation) for how to
install it). No C compiler is needed: everything builds with
`CGO_ENABLED=0`.

```
$ go run ./cmd/train     # optional: marubatsu_model.tflite is checked in
$ go run .               # you are o and move first; cells are 1-9
$ go run . -sente        # the model moves first
$ go run . -demo         # watch the model play itself
$ go run . -eval         # score the LiteRT model vs random and vs minimax
```

```
$ go run .
あなたは o です。マスは 1-9 で指定してください。
...
モデルは 8 に (97.8%)
```

## License

MIT

## Author

Yasuhiro Matsumoto (a.k.a. mattn)
