package studio

import (
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"testing"

	"tolk/internal/recipe"
	"tolk/internal/trainer"
)

// show returns st as text that two statuses share exactly when they are
// equal, NaN to NaN, with what their pointers point to.
func show(st Status) string {
	var r recipe.Recipe
	var p trainer.Point
	if st.Recipe != nil {
		r = *st.Recipe
	}
	if st.Last != nil {
		p = *st.Last
	}
	hasRecipe, hasLast := st.Recipe != nil, st.Last != nil
	st.Recipe, st.Last = nil, nil
	return fmt.Sprintf("%+v recipe %v %+v last %v %+v", st, hasRecipe, r, hasLast, p)
}

// TestStatusJSON is D10: a status in JSON under the keys the page reads,
// with null for every number that is NaN or ±Inf, which JSON cannot write,
// and read back as the same status, but for NaN in place of ±Inf. The first
// three cases are the JSON in full: every number unknown, every one known
// and distinct, so that each key holds its own field, and an empty status.
// The runs of a status (D15) are in it too, with their val losses.
func TestStatusJSON(t *testing.T) {
	inf, nan := math.Inf(1), math.NaN()
	r := small()
	zero := jsonOf(t, recipe.Recipe{}) // the recipe of a run summary written by hand
	for _, c := range []struct {
		name string
		st   Status
		json string // the whole JSON, if not ""
	}{
		{"every number unknown", Status{State: Done, Built: 3, Command: "go run ./cmd/mlp", Params: 41, Step: 7, Steps: 30,
			Last:    &trainer.Point{Step: 7, Batch: inf, Train: nan, Val: -inf, Norm: nan, MaxNorm: inf, Clipped: 2},
			Elapsed: nan, PerSec: inf, Left: nan, Evaluating: -inf, Baseline: nan, TrainBits: 1.25, ValBits: 1.5, Note: "diverged at step 7", Err: "x",
			Runs: []RunSummary{{N: 1, Shape: "n = 2", Command: "go run ./cmd/mlp", Note: "diverged at step 7", Steps: 7, Val: nan, ValBits: 1.5},
				{N: 2, Val: -inf}}},
			`{"state":"done","built":3,"recipe":null,"command":"go run ./cmd/mlp","params":41,"step":7,"steps":30,"resumable":false,"chat":false,"said":0,` +
				`"trainBits":1.25,"valBits":1.5,"note":"diverged at step 7","err":"x",` +
				`"runs":[{"n":1,"recipe":` + zero + `,"shape":"n = 2","command":"go run ./cmd/mlp","note":"diverged at step 7",` +
				`"steps":7,"valBits":1.5,"val":null},{"n":2,"recipe":` + zero + `,"shape":"","command":"","note":"","steps":0,"valBits":0,"val":null}],` +
				`"last":{"step":7,"batch":null,"train":null,"val":null,"norm":null,"maxNorm":null,"clipped":2},` +
				`"elapsed":null,"perSec":null,"left":null,"evaluating":null,"baseline":null}`},
		{"every number known", Status{State: Done, Built: 4, Params: 41, Step: 12, Steps: 30, Resumable: true, Chat: true, Said: 5,
			Last:    &trainer.Point{Step: 10, Batch: 1.5, Train: 1.25, Val: 1.375, Norm: 0.75, MaxNorm: 0.875, Clipped: 3},
			Elapsed: 0.125, PerSec: 96, Left: 0.1875, Evaluating: 0.0625, Baseline: 2.5, TrainBits: 1.125, ValBits: 1.0625,
			Runs: []RunSummary{{N: 3, Steps: 5, Val: 1.125}}},
			`{"state":"done","built":4,"recipe":null,"command":"","params":41,"step":12,"steps":30,"resumable":true,"chat":true,"said":5,` +
				`"trainBits":1.125,"valBits":1.0625,"note":"","err":"",` +
				`"runs":[{"n":3,"recipe":` + zero + `,"shape":"","command":"","note":"","steps":5,"valBits":0,"val":1.125}],` +
				`"last":{"step":10,"batch":1.5,"train":1.25,"val":1.375,"norm":0.75,"maxNorm":0.875,"clipped":3},` +
				`"elapsed":0.125,"perSec":96,"left":0.1875,"evaluating":0.0625,"baseline":2.5}`},
		{"empty", Status{State: Empty, Left: nan, Runs: []RunSummary{}},
			`{"state":"empty","built":0,"recipe":null,"command":"","params":0,"step":0,"steps":0,"resumable":false,"chat":false,"said":0,"trainBits":0,"valBits":0,` +
				`"note":"","err":"","runs":[],"last":null,"elapsed":0,"perSec":0,"left":null,"evaluating":0,"baseline":0}`},
		{"training", Status{State: Training, Recipe: &r, Command: "go run ./cmd/mlp -context 2", Params: 41, Step: 12, Steps: 30,
			Last:    &trainer.Point{Step: 10, Batch: 1.0986, Train: 1.05, Val: 1.1, Norm: 0.25, MaxNorm: 0.5, Clipped: 0},
			Elapsed: 0.125, PerSec: 96, Left: 0.1875, Evaluating: 0.0625, Baseline: 0.1234567890123456789,
			Runs: []RunSummary{{N: 1, Recipe: r, Shape: r.Shape(), Command: commandLine(r, CPU), Note: "done: 30 steps", Steps: 30,
				Val: 0.9876543210987654321}, {N: 2, Recipe: r, Val: inf}}}, ""},
		{"at step 0", Status{State: Training, Recipe: &r, Last: &trainer.Point{Batch: nan, Train: 1.1, Val: 1.2, Norm: nan, MaxNorm: nan},
			Left: nan, Baseline: 1e-300}, ""},
	} {
		b, err := json.Marshal(c.st)
		if err != nil {
			t.Errorf("%s: %v", c.name, err)
			continue
		}
		if c.json != "" && string(b) != c.json {
			t.Errorf("%s: JSON\n%s\nwant\n%s", c.name, b, c.json)
		}
		var back Status
		if err := json.Unmarshal(b, &back); err != nil {
			t.Errorf("%s: %v", c.name, err)
			continue
		}
		want := c.st
		if p := c.st.Last; p != nil {
			q := *p
			for _, x := range []*float64{&q.Batch, &q.Train, &q.Val, &q.Norm, &q.MaxNorm} {
				if math.IsInf(*x, 0) {
					*x = nan
				}
			}
			want.Last = &q
		}
		want.Runs = slices.Clone(want.Runs)
		vals := []*float64{&want.Elapsed, &want.PerSec, &want.Left, &want.Evaluating, &want.Baseline}
		for i := range want.Runs {
			vals = append(vals, &want.Runs[i].Val)
		}
		for _, x := range vals {
			if math.IsInf(*x, 0) {
				*x = nan
			}
		}
		if got := show(back); got != show(want) {
			t.Errorf("%s: read back as\n%s\nwant\n%s", c.name, got, show(want))
		}
	}
	var st Status
	for _, bad := range []string{`{"left":"1"}`, `{"last":{"val":true}}`, `{"state":1}`, `{"runs":[{"val":"1"}]}`, `[`} {
		if err := json.Unmarshal([]byte(bad), &st); err == nil {
			t.Errorf("Unmarshal(%s): no error", bad)
		}
	}
}

// TestScoreJSON (D18): a score in JSON under the keys the page reads,
// Losses as "loss", with null for a loss, a mean or bits per byte that is NaN
// or ±Inf, and read back as the same score, but for NaN in place of ±Inf.
func TestScoreJSON(t *testing.T) {
	inf, nan := math.Inf(1), math.NaN()
	for _, c := range []struct {
		name string
		sc   Score
		json string
	}{
		{"known", Score{Pieces: []string{"ą", "\n", "<"}, Tokens: []int{2, 1, 1}, Losses: []float64{0.125, 2.5, 0.1234567890123456789}, Mean: 0.9,
			Bits: 0.75, Uniform: math.Log(65), Unit: "token", Step: 1234},
			`{"pieces":["ą","\n","\u003c"],"tokens":[2,1,1],"uniform":4.174387269895637,"unit":"token","step":1234,` +
				`"loss":[0.125,2.5,0.12345678901234568],"mean":0.9,"bits":0.75}`},
		{"unknown", Score{Pieces: []string{"a", "b", "c"}, Tokens: []int{1, 1, 1}, Losses: []float64{nan, inf, -inf}, Mean: nan, Bits: inf,
			Uniform: 1, Unit: "character"},
			`{"pieces":["a","b","c"],"tokens":[1,1,1],"uniform":1,"unit":"character","step":0,"loss":[null,null,null],"mean":null,"bits":null}`},
	} {
		b, err := json.Marshal(c.sc)
		if err != nil || string(b) != c.json {
			t.Errorf("%s: JSON\n%s (%v)\nwant\n%s", c.name, b, err, c.json)
		}
		var back Score
		if err := json.Unmarshal(b, &back); err != nil {
			t.Errorf("%s: %v", c.name, err)
			continue
		}
		want := c.sc
		want.Losses = slices.Clone(want.Losses)
		for _, x := range append([]*float64{&want.Mean, &want.Bits}, pointers(want.Losses)...) {
			if math.IsInf(*x, 0) {
				*x = nan
			}
		}
		if got := fmt.Sprintf("%+v", back); got != fmt.Sprintf("%+v", want) {
			t.Errorf("%s: read back as\n%s\nwant\n%+v", c.name, got, want)
		}
	}
	var sc Score
	for _, bad := range []string{`{"loss":[1,"2"]}`, `{"mean":"1"}`, `{"bits":"1"}`, `{"pieces":"ab"}`, `[`} {
		if err := json.Unmarshal([]byte(bad), &sc); err == nil {
			t.Errorf("Unmarshal(%s): no error", bad)
		}
	}
}

// pointers returns a pointer to each number of xs.
func pointers(xs []float64) []*float64 {
	ps := make([]*float64, len(xs))
	for i := range xs {
		ps[i] = &xs[i]
	}
	return ps
}
