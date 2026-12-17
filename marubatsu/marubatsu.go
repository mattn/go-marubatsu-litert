// Package marubatsu holds what the trainer and the player share: the board,
// the rules, the perfect-play opponent and the policy input encoding.
package marubatsu

import (
	"math/rand"
	"strings"
)

// Cell contents. 先手 is ○, 後手 is ×.
const (
	Empty = iota
	Maru  // ○
	Batsu // ×
)

// Board is the nine cells, row-major.
type Board [9]int8

// Dim is the policy network input size: every cell one-hot encoded as
// empty / mine / theirs, from the point of view of the player to move.
const Dim = 9 * 3

var lines = [8][3]int{
	{0, 1, 2}, {3, 4, 5}, {6, 7, 8}, // rows
	{0, 3, 6}, {1, 4, 7}, {2, 5, 8}, // columns
	{0, 4, 8}, {2, 4, 6}, // diagonals
}

// Winner returns Maru or Batsu if someone has three in a row, or Empty.
func (b Board) Winner() int8 {
	for _, l := range lines {
		if v := b[l[0]]; v != Empty && v == b[l[1]] && v == b[l[2]] {
			return v
		}
	}
	return Empty
}

// Full reports whether no move is left.
func (b Board) Full() bool {
	for _, v := range b {
		if v == Empty {
			return false
		}
	}
	return true
}

// Legal returns the empty cells.
func (b Board) Legal() []int {
	var moves []int
	for i, v := range b {
		if v == Empty {
			moves = append(moves, i)
		}
	}
	return moves
}

// Other returns the opponent of player.
func Other(player int8) int8 {
	if player == Maru {
		return Batsu
	}
	return Maru
}

// Encode one-hot encodes the board for the given player to move:
// [empty, mine, theirs] per cell.
func (b Board) Encode(player int8) [Dim]float32 {
	var x [Dim]float32
	for i, v := range b {
		switch v {
		case Empty:
			x[i*3] = 1
		case player:
			x[i*3+1] = 1
		default:
			x[i*3+2] = 1
		}
	}
	return x
}

// Render draws the board with o, x and cell numbers 1-9 for empty cells.
// Everything is ASCII on purpose: ○, × and the box-drawing characters are
// all East Asian Ambiguous width, so a board drawn with them falls apart on
// some fonts and terminals.
func (b Board) Render() string {
	var sb strings.Builder
	for y := 0; y < 3; y++ {
		if y > 0 {
			sb.WriteString("-+-+-\n")
		}
		for x := 0; x < 3; x++ {
			if x > 0 {
				sb.WriteString("|")
			}
			switch b[y*3+x] {
			case Maru:
				sb.WriteString("o")
			case Batsu:
				sb.WriteString("x")
			default:
				sb.WriteByte(byte('1' + y*3 + x))
			}
		}
		sb.WriteString("\n")
	}
	return sb.String()
}

type position struct {
	board  Board
	player int8
}

// memo caches minimax values for the player to move.
var memo = map[position]int8{}

// value returns +1 if the player to move can force a win, 0 a draw, -1 a
// loss, assuming perfect play on both sides.
func value(b Board, player int8) int8 {
	if b.Winner() != Empty {
		// the previous move completed a line: the player to move has lost
		return -1
	}
	if b.Full() {
		return 0
	}
	key := position{b, player}
	if v, ok := memo[key]; ok {
		return v
	}
	best := int8(-2)
	for _, m := range b.Legal() {
		b[m] = player
		v := -value(b, Other(player))
		b[m] = Empty
		if v > best {
			best = v
		}
	}
	memo[key] = best
	return best
}

// Perfect returns a uniformly random optimal move for the player to move.
func Perfect(b Board, player int8, r *rand.Rand) int {
	best := int8(-2)
	var moves []int
	for _, m := range b.Legal() {
		b[m] = player
		v := -value(b, Other(player))
		b[m] = Empty
		if v > best {
			best, moves = v, moves[:0]
		}
		if v == best {
			moves = append(moves, m)
		}
	}
	return moves[r.Intn(len(moves))]
}
