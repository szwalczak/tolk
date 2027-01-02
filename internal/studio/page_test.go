package studio

import (
	"encoding/json"
	"io/fs"
	"maps"
	"math"
	"net/http/httptest"
	"os"
	"os/exec"
	"reflect"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"

	"tolk/internal/chat"
	"tolk/internal/recipe"
	"tolk/internal/testutil"
	"tolk/internal/trainer"
)

// pageTypes are the files of the page (D12, and D5 of
// tasks/07b-studio-ux.md) and the media types they are served with: a module
// script needs a JavaScript type, or the browser refuses to run it.
var pageTypes = map[string]string{
	"index.html": "text/html",
	"style.css":  "text/css",
	"app.js":     "text/javascript",
	"logic.mjs":  "text/javascript",
	"logo.png":   "image/png",
	"icon.png":   "image/png",
}

// maxImage is the most bytes of an image of the page (D6 of
// tasks/07b-studio-ux.md): the copies made for the screen are a few kB, and
// the originals in assets/, 53 and 104 kB, must not be embedded instead.
const maxImage = 32 << 10

// TestPageFiles is D12 and done-when 5: the program embeds the page's six
// files and no other (not logic.test.mjs), serves each with its type, and
// everything they load is one of them: the /static/ paths that index.html
// names and the modules that a script imports. Every file but index.html is
// loaded. The two images are PNGs of at most maxImage bytes. The four text
// files name no URL with a scheme or one that starts with //, so the page
// loads nothing from outside the program; the help's links to Wikipedia, which
// a reader follows and which load nothing, are the one exception
// (TestPageLinks). None parses text as HTML; and the page shows the charts
// that Chart draws. The bytes of a PNG may spell any of these by chance, so
// they are looked for in the text files only.
func TestPageFiles(t *testing.T) {
	srv := serve(t, newSession(t, testutil.CorpusDir(t, abText)))
	entries, err := fs.ReadDir(static, ".")
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, e := range entries {
		names = append(names, e.Name())
	}
	if want := slices.Sorted(maps.Keys(pageTypes)); !slices.Equal(names, want) {
		t.Errorf("embedded %q, want %q", names, want)
	}
	ref := regexp.MustCompile(`(?:src|href)="/static/([^"]+)"|from "\./([^"]+)"`)
	// A URL with a scheme, or one that starts with // and takes the page's.
	outside := regexp.MustCompile(`://|["'(=]//`)
	// A link of the help, whose URL is taken out before outside looks.
	wiki := regexp.MustCompile(`<a href="https://en\.wikipedia\.org/wiki/[^"]*"`)
	// What would parse text as HTML (D12).
	html := regexp.MustCompile(`innerHTML|outerHTML|insertAdjacentHTML|document\.write`)
	chart := regexp.MustCompile(`data-chart="([^"]+)"`)
	loaded, drawn := map[string]bool{}, map[string]bool{}
	for name, typ := range pageTypes {
		b, err := fs.ReadFile(static, name)
		if err != nil {
			t.Fatal(err)
		}
		if typ == "image/png" {
			if !strings.HasPrefix(string(b), "\x89PNG\r\n\x1a\n") || len(b) > maxImage {
				t.Errorf("%s: %d bytes, starting %q; want a PNG of at most %d", name, len(b), b[:min(8, len(b))], maxImage)
			}
		} else {
			for re, s := range map[*regexp.Regexp][]byte{outside: wiki.ReplaceAll(b, []byte("<a")), html: b} {
				if i := re.FindIndex(s); i != nil {
					t.Errorf("%s has %q", name, s[max(0, i[0]-20):min(len(s), i[1]+20)])
				}
			}
			for _, m := range ref.FindAllStringSubmatch(string(b), -1) {
				loaded[m[1]+m[2]] = true
			}
			for _, m := range chart.FindAllStringSubmatch(string(b), -1) {
				drawn[m[1]] = true
			}
		}
		path := "/static/" + name
		if name == "index.html" {
			path = "/"
		}
		code, got, body, err := request(srv.Client(), "GET", srv.URL+path, "")
		if err != nil || code != 200 || got != typ || body != string(b) {
			t.Errorf("GET %s: %d %s (%v), want 200 %s and the file", path, code, got, err, typ)
		}
	}
	for name := range loaded {
		if pageTypes[name] == "" {
			t.Errorf("the page loads %s, which is not one of its files", name)
		}
	}
	for name := range pageTypes {
		if name != "index.html" && !loaded[name] {
			t.Errorf("no file of the page loads %s", name)
		}
	}
	if got, want := slices.Sorted(maps.Keys(drawn)), slices.Sorted(maps.Keys(charts)); !slices.Equal(got, want) {
		t.Errorf("the page shows the charts %q, want those that Chart draws, %q", got, want)
	}
}

// pageText returns the text file name of the page as the program embeds it.
func pageText(t *testing.T, name string) string {
	t.Helper()
	b, err := fs.ReadFile(static, name)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

// TestPageTabs is D3 of tasks/07b-studio-ux.md: the page has the tabs Train,
// Sample and, since D8 of tasks/13-conversation.md, Chat; the fragments that it
// links to are those of their panels, and no element has one of them as its id,
// or the browser would scroll to that element when the tab is shown.
func TestPageTabs(t *testing.T) {
	page := pageText(t, "index.html")
	attr := func(re string) map[string]bool {
		set := map[string]bool{}
		for _, m := range regexp.MustCompile(re).FindAllStringSubmatch(page, -1) {
			set[m[1]] = true
		}
		return set
	}
	tabs, links := attr(`data-tab="([^"]*)"`), attr(`href="#([^"]*)"`)
	if want := map[string]bool{"train": true, "sample": true, "chat": true}; !maps.Equal(tabs, want) || !maps.Equal(links, want) {
		t.Errorf("the page has the tabs %q and links to the fragments %q, want %q",
			slices.Sorted(maps.Keys(tabs)), slices.Sorted(maps.Keys(links)), slices.Sorted(maps.Keys(want)))
	}
	for id := range attr(`\sid="([^"]*)"`) {
		if tabs[id] {
			t.Errorf("an element's id is %q, a tab's fragment", id)
		}
	}
}

// TestPageHelp is D4 and D6 of tasks/07b-studio-ux.md, on index.html:
//   - each input, select and textarea of each form, and each data-run key of
//     the run panel, is explained by exactly one entry of the help,
//     data-explains="recipe.lr" or "run.val", and no entry explains anything
//     else, nor does a title hint, which a pointer at rest shows and a
//     keyboard never does;
//   - every dialog is labelled by its heading, has a Close, a "×" labelled
//     so, that a form of method dialog submits, and lies inside no form, where
//     the parser would drop that one;
//   - each part of the page, a card or a group of the recipe, has one "?"
//     after its heading, About it, which is type="button", or it would
//     submit the recipe from a legend;
//   - each "?" opens the dialog whose heading its label names, and each
//     dialog is opened by one "?".
func TestPageHelp(t *testing.T) {
	page := pageText(t, "index.html")
	all := func(re, s string) [][]string { return regexp.MustCompile(re).FindAllStringSubmatch(s, -1) }

	want := map[string]bool{}
	for _, form := range all(`(?s)<form name="([^"]+)">(.*?)</form>`, page) {
		for _, m := range all(`<(?:input|select|textarea)\s[^>]*name="([^"]+)"`, form[2]) {
			want[form[1]+"."+m[1]] = true
		}
	}
	start := strings.Index(page, `<section id="run-part"`)
	end := strings.Index(page[max(start, 0):], "</section>")
	if start < 0 || end < 0 {
		t.Fatal("index.html has no run panel")
	}
	for _, m := range all(`data-run="([^"]+)"`, page[start:start+end]) {
		want["run."+m[1]] = true
	}
	explained := map[string]int{}
	for _, m := range all(`data-explains="([^"]*)"`, page) {
		explained[m[1]]++
	}
	for _, name := range slices.Sorted(maps.Keys(want)) {
		if explained[name] != 1 {
			t.Errorf("%s is explained by %d entries, want 1", name, explained[name])
		}
	}
	for name := range explained {
		if !want[name] {
			t.Errorf("an entry explains %s, which the page does not have", name)
		}
	}
	if hint := regexp.MustCompile(`\stitle="[^"]*"`).FindString(page); hint != "" {
		t.Errorf("an element has the hint%s, which the help replaces (D4)", hint)
	}

	headings := map[string]string{} // each dialog's heading, by its id
	for _, m := range all(`(?s)<dialog id="([^"]+)" aria-labelledby="([^"]+)">(.*?)</dialog>`, page) {
		id, label, body := m[1], m[2], m[3]
		h := regexp.MustCompile(`<h2 id="` + regexp.QuoteMeta(label) + `">([^<]+)</h2>`).FindStringSubmatch(body)
		if h == nil {
			t.Errorf("the dialog %s is labelled by %s, which is not its heading", id, label)
			continue
		}
		if !strings.Contains(body, `<form method="dialog"><button class="close" aria-label="Close">×</button></form>`) {
			t.Errorf("the dialog %s has no Close", id)
		}
		headings[id] = h[1]
	}
	if n := strings.Count(page, "<dialog"); len(headings) != n || n == 0 {
		t.Errorf("%d of the %d dialogs have an id and a heading that labels them", len(headings), n)
	}
	for _, at := range regexp.MustCompile(`<dialog`).FindAllStringIndex(page, -1) {
		if before := page[:at[0]]; strings.Count(before, "<form") != strings.Count(before, "</form>") {
			t.Errorf("a dialog inside a form, at byte %d", at[0])
		}
	}

	// A card's heading is an <h2> with no id, which a dialog's has, and a
	// group's is its <legend>.
	help := all(`<(?:h2|legend)>([^<]+)</(?:h2|legend)>\s*`+
		`<button type="button" class="help" data-help="([^"]+)" aria-label="About ([^"]+)">\?</button>`, page)
	if n := strings.Count(page, "data-help="); len(help) != n {
		t.Errorf("%d of the %d buttons that open a dialog are a \"?\" of type button with a label, after a heading",
			len(help), n)
	}
	if parts := strings.Count(page, "<section") + strings.Count(page, "<fieldset>"); len(help) != parts {
		t.Errorf("%d \"?\" for %d parts", len(help), parts)
	}
	opened := map[string]int{}
	for _, m := range help {
		part, id, about := m[1], m[2], m[3]
		if about != part {
			t.Errorf("the \"?\" after the heading %s is About %s", part, about)
		}
		if heading, ok := headings[id]; !ok || heading != about {
			t.Errorf("the \"?\" About %s opens %s, whose heading is %q", about, id, heading)
		}
		opened[id]++
	}
	for id := range headings {
		if opened[id] != 1 {
			t.Errorf("the dialog %s is opened by %d \"?\", want 1", id, opened[id])
		}
	}
}

// TestPageLinks holds the help's links out of the page, on index.html:
//   - each goes to an article of the English Wikipedia, over https, and opens
//     in a new tab, target="_blank", so that the page keeps its forms; a
//     browser opens such a tab with noopener, so it cannot reach back;
//   - each lies in a dialog, and no dialog has one link twice: a term is
//     linked once in each, where it is named first or explained.
func TestPageLinks(t *testing.T) {
	page := pageText(t, "index.html")
	article := regexp.MustCompile(`^https://en\.wikipedia\.org/wiki/[^\s"#/]+(?:#[^\s"]+)?$`)

	dialogs := regexp.MustCompile(`(?s)<dialog id="([^"]+)".*?</dialog>`).FindAllStringSubmatchIndex(page, -1)
	in := func(at int) string { // the id of the dialog that holds byte at, or ""
		for _, d := range dialogs {
			if d[0] <= at && at < d[1] {
				return page[d[2]:d[3]]
			}
		}
		return ""
	}
	attr := regexp.MustCompile(`\shref="([^"]*)"`)
	links := 0
	seen := map[string]bool{} // dialog id and href
	for _, m := range regexp.MustCompile(`<a\s[^>]*>`).FindAllStringIndex(page, -1) {
		tag := page[m[0]:m[1]]
		href := attr.FindStringSubmatch(tag)
		if href == nil || strings.HasPrefix(href[1], "#") || strings.HasPrefix(href[1], "/") {
			continue // a tab, or a file the studio serves
		}
		links++
		if !article.MatchString(href[1]) {
			t.Errorf("a link goes to %s, which is no article of the English Wikipedia", href[1])
		}
		if !strings.Contains(tag, ` target="_blank"`) {
			t.Errorf("the link to %s opens in the page's own tab", href[1])
		}
		id := in(m[0])
		if id == "" {
			t.Errorf("the link to %s lies outside the help", href[1])
			continue
		}
		if seen[id+" "+href[1]] {
			t.Errorf("the dialog %s links %s twice", id, href[1])
		}
		seen[id+" "+href[1]] = true
	}
	if links == 0 {
		t.Error("the help has no link out of the page")
	}
}

// luminance is WCAG's relative luminance of the sRGB color #rrggbb (design
// note 2 of tasks/07b-studio-ux.md): each channel c, in [0, 1], linearized,
// c/12.92 up to 0.04045 and ((c + 0.055)/1.055)^2.4 above, then weighed by
// how bright the eye sees it, green ten times as much as blue.
func luminance(hex string) float64 {
	var lin [3]float64
	for i := range lin {
		v, err := strconv.ParseUint(hex[1+2*i:3+2*i], 16, 8)
		if err != nil {
			panic(err)
		}
		c := float64(v) / 255
		if c <= 0.04045 {
			lin[i] = c / 12.92
		} else {
			lin[i] = math.Pow((c+0.055)/1.055, 2.4)
		}
	}
	return 0.2126*lin[0] + 0.7152*lin[1] + 0.0722*lin[2]
}

// contrast is WCAG's contrast of two colors #rrggbb, (L₁ + 0.05)/(L₂ + 0.05)
// with the lighter over the darker: from 1 to 21.
func contrast(a, b string) float64 {
	la, lb := luminance(a), luminance(b)
	return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)
}

// TestPageContrast is done-when 4 of tasks/07b-studio-ux.md. contrast gives
// the known values, among them design note 2's for shadcn's own colors. Then,
// on the color tokens of style.css itself, every pair that the page draws text
// with reaches WCAG's AA, 4.5:1, and the focus ring on grey 3:1. Every color
// token is in a pair or draws no text, so a token added later is measured too.
// No rule fades text by an opacity, which the pairs would not see, but a
// disabled button's.
func TestPageContrast(t *testing.T) {
	for _, c := range []struct {
		a, b string
		want float64
	}{
		{"#ffffff", "#000000", 21},
		{"#000000", "#ffffff", 21},
		{"#71717a", "#ffffff", 4.83}, // shadcn's zinc-500 on white
		{"#71717a", "#f4f4f5", 4.40}, // and on zinc-100, where it fails
		{"#ffffff", "#ef4444", 3.76}, // white on shadcn's red-500
	} {
		if got := contrast(c.a, c.b); !(math.Abs(got-c.want) <= 0.005) {
			t.Errorf("contrast(%s, %s) = %.4f, want %.2f", c.a, c.b, got, c.want)
		}
	}
	css := pageText(t, "style.css")
	tokens := map[string]string{}
	for _, m := range regexp.MustCompile(`--([a-z-]+): (#[0-9a-f]{6});`).FindAllStringSubmatch(css, -1) {
		tokens[m[1]] = m[2]
	}
	for _, m := range regexp.MustCompile(`([^{}]+)\{[^{}]*opacity:`).FindAllStringSubmatch(css, -1) {
		if rule := strings.TrimSpace(m[1]); rule != "button:disabled" {
			t.Errorf("the rule %q fades its text, which no pair measures", rule)
		}
	}
	pairs := []struct {
		fg, bg string
		min    float64
	}{
		{"foreground", "background", 4.5},          // text, and the tab shown
		{"muted-foreground", "background", 4.5},    // labels of numbers, notes, placeholders, a reply that the model no longer reads
		{"muted-foreground", "muted", 4.5},         // a sample's prompt, a command in the list of runs, a tab not shown, a question no longer read
		{"foreground", "muted", 4.5},               // code, the run's command, a question of the conversation
		{"primary-foreground", "primary", 4.5},     // a primary button
		{"primary-foreground", "destructive", 4.5}, // Stop
		{"destructive", "background", 4.5},         // an error line
		{"brand", "background", 4.5},               // a link, a sample's special token, and the focus ring on white
		{"foreground", "plot-red", 4.5},            // a piece scored at full heat
		{"brand", "muted", 3},                      // the focus ring on the tabs' track
	}
	// The hairlines, and the edge of an input, which design note 2 does not
	// hold to 3:1, draw no text; nor does the bar's dot, beside the state in
	// words.
	measured := map[string]bool{"border": true, "input": true}
	for _, p := range pairs {
		fg, bg := tokens[p.fg], tokens[p.bg]
		if fg == "" || bg == "" {
			t.Errorf("style.css has no color --%s or no --%s", p.fg, p.bg)
			continue
		}
		measured[p.fg], measured[p.bg] = true, true
		if c := contrast(fg, bg); !(c >= p.min) {
			t.Errorf("--%s on --%s: %.2f, want at least %.1f", p.fg, p.bg, c, p.min)
		}
	}
	for name := range tokens {
		if !measured[name] {
			t.Errorf("--%s is a color in no pair that this test measures", name)
		}
	}
}

// kinds returns the fields of recipe.Recipe as logic.mjs's fields has them:
// for each, in order, its JSON key and the kind of its value, "int" for a
// whole number, "float", "bool", or "choice" for a string. A field whose JSON
// is left out at its zero value (omitempty) is not the page's: the precision,
// which stays out of the studio (D16 of tasks/11-modern.md). Every other field
// is written at its zero value too, so that the page reads each from every
// recipe that the server sends.
func kinds() [][2]string {
	kind := map[reflect.Kind]string{reflect.Int: "int", reflect.Uint64: "int", reflect.Float64: "float",
		reflect.Bool: "bool", reflect.String: "choice"}
	var fields [][2]string
	for f := range reflect.TypeFor[recipe.Recipe]().Fields() {
		if key, opt, _ := strings.Cut(f.Tag.Get("json"), ","); opt != "omitempty" {
			fields = append(fields, [2]string{key, kind[f.Type.Kind()]})
		}
	}
	return fields
}

// TestPageData: testdata/page.json, which logic.test.mjs reads, holds what
// the server sends and decides: the fields of a recipe with their kinds
// (kinds), the body of /api/presets, statuses in each state as JSON (D10)
// with their runs (D15), the states that each action needs (needs), the
// most runs that the compare chart draws (maxCompare), the scores of a
// text by a model that has trained, by one that diverged (D18), by a GPT on
// tokens and by GPT-2 (step 10 of tasks/10-gpt2.md), and of a conversation
// (step 6 of tasks/13-conversation.md) the turns, the streams of a reply and of
// one that failed, byte for byte, and every way that a reply ends. So the page's
// tests run on the server's keys, kinds and nulls, its buttons follow the
// server's states, and it lets no more runs be ticked than Compare draws. The
// statuses' numbers are made up, but each is a status that a session can show
// (consistent), among them a run stopped that can be resumed, phase 8's first
// model on the stories loaded from its checkpoint (step 12 of
// tasks/08-tinystories.md), a GPT training on the GPU (Device), and a chat model
// that replies (step 5 of tasks/13-conversation.md); so are the scores' losses, of
// which one is past ln V.
func TestPageData(t *testing.T) {
	srv := serve(t, newSession(t, testutil.CorpusDir(t, abText)))
	_, _, presets, err := request(srv.Client(), "GET", srv.URL+"/api/presets", "")
	if err != nil {
		t.Fatal(err)
	}
	nan, inf := math.NaN(), math.Inf(1)
	p4, p5, p7, fast, stories := recipe.Phase4(), recipe.Phase5(), recipe.Phase7Sweep(), recipe.Phase4(), recipe.Phase7()
	fast.LR = 30
	stories.Corpus, stories.Vocab, stories.Context, stories.Dropout, stories.Beta2, stories.WD = "tinystories", 4096, 256, 0, 0.95, 0.1
	stories.Warmup, stories.Steps, stories.Accum, stories.Every, stories.Eval = 330, 3300, 4, 250, 524288
	talks := recipe.Phase7()
	talks.Corpus, talks.Base, talks.Vocab, talks.Context, talks.Emb, talks.Layers, talks.Heads = "oasst", recipe.BaseGPT2, 50260, 1024, 768, 12, 12
	talks.Dropout, talks.Batch, talks.Accum, talks.Budget, talks.Eval, talks.LR, talks.Beta2, talks.WD = 0, 1, 1, 4096, 0, 3e-5, 0.95, 0
	talks.Warmup, talks.Steps, talks.Every, talks.Clip = 28, 930, 31, 1
	run := func(n int, r recipe.Recipe, note string, steps int, val float64) RunSummary {
		return RunSummary{N: n, Recipe: r, Shape: r.Shape(), Command: commandLine(r, CPU), Note: note, Steps: steps, Val: val, ValBits: 1.5}
	}
	done := run(1, p4, "done: 50000 steps", 50000, 1.7689)
	stopped := "stopped at step 1234 of 50000; the rate is still 0.00299, not the schedule's end, 0.0003"
	diverged := "diverged at step 7: the minibatch loss is not finite"
	tuned := "loaded from final.ckpt: stopped at step 620 of 930; the rate is still 1e-05, not the schedule's end, 3e-06"
	loaded := "loaded from s27.ckpt: stopped at step 1000 of 3300; the rate is still 0.0025, not the schedule's end, 0.0003"
	statuses := map[string]Status{
		"empty": {State: Empty, Left: nan, Runs: []RunSummary{}},
		"ready": {State: Ready, Built: 1, Recipe: &p4, Command: commandLine(p4, CPU), Params: 50769, Steps: 50000, Left: nan,
			Baseline: 2.4547, Runs: []RunSummary{}},
		"training": {State: Training, Built: 2, Recipe: &p5, Command: commandLine(p5, CPU), Params: 150913, Step: 1234, Steps: 50000,
			Last:    &trainer.Point{Step: 1000, Batch: 1.75, Train: 1.6, Val: 1.65, Norm: 0.5, MaxNorm: 1.25},
			Elapsed: 10.5, PerSec: 1234 / 10.5, Left: 414.95, Evaluating: 0.089, Baseline: 2.4547, Runs: []RunSummary{done}},
		"stopped": {State: Done, Built: 2, Recipe: &p5, Command: commandLine(p5, CPU), Params: 150913, Step: 1234, Steps: 50000,
			Last:    &trainer.Point{Step: 1234, Batch: 1.7, Train: 1.55, Val: 1.6125, Norm: 0.5, MaxNorm: 1, Clipped: 3},
			Elapsed: 14.6, PerSec: 1234 / 14.6, Left: nan, Evaluating: 0.2534, Baseline: 2.4547, Note: stopped, Resumable: true,
			Runs: []RunSummary{done, run(2, p5, stopped, 1234, 1.6125)}},
		"loaded": {State: Done, Built: 3, Recipe: &stories, Command: commandLine(stories, CPU), Params: 1350400, Step: 1000, Steps: 3300,
			Last: &trainer.Point{Step: 1000, Batch: 2.25, Train: 2.125, Val: 2.0625, Norm: 0.375, MaxNorm: 0.5}, Left: nan,
			Baseline: 3.5151, Note: loaded, Resumable: true,
			Runs: []RunSummary{done, run(2, p5, stopped, 1234, 1.6125), run(3, stories, loaded, 1000, 2.0625)}},
		"gpt": {State: Training, Built: 1, Recipe: &p7, Command: commandLine(p7, GPU), Params: 208320, Step: 1234, Steps: 3000,
			Last:    &trainer.Point{Step: 1000, Batch: 1.75, Train: 1.6, Val: 1.65, Norm: 0.5, MaxNorm: 1.25},
			Elapsed: 150, PerSec: 1234.0 / 150, Left: 214.68, Evaluating: 0.2, Baseline: 2.4547, Runs: []RunSummary{}},
		"diverged": {State: Done, Built: 1, Recipe: &fast, Command: commandLine(fast, CPU), Params: 50769, Step: 7, Steps: 50000,
			Last:    &trainer.Point{Step: 7, Batch: inf, Train: nan, Val: nan, Norm: nan, MaxNorm: inf},
			Elapsed: 0.05, PerSec: 7 / 0.05, Left: nan, Baseline: 2.4547, Note: diverged,
			Runs: []RunSummary{run(1, fast, diverged, 7, nan)}},
	}
	statuses["replying"] = Status{State: Replying, Built: 1, Recipe: &talks, Command: commandLine(talks, CPU), Params: 124442112, Step: 620, Steps: 930,
		Last: &trainer.Point{Step: 620, Batch: 2, Train: 1.875, Val: 2.125, Norm: 1, MaxNorm: 2}, Left: nan, Baseline: nan, Note: tuned,
		Chat: true, Said: 3, Runs: []RunSummary{run(1, talks, tuned, 620, 2.125)}}
	for name, st := range statuses {
		if st.Recipe != nil {
			st.TrainBits, st.ValBits = 1.25, 1.5
			statuses[name] = st
		}
		if err := consistent(st); err != nil {
			t.Errorf("the status %s: %v", name, err)
		}
	}
	uniform := math.Log(65)
	scores := map[string]Score{
		"trained": {Pieces: strings.Split("To be\n", ""), Tokens: []int{1, 1, 1, 1, 1, 1}, Losses: []float64{2.5, 0.75, 0.125, 3, 0.5, 6},
			Mean: 12.875 / 6, Bits: 12.875 / (6 * math.Ln2), Uniform: uniform, Unit: "character", Step: 1234},
		"diverged": {Pieces: []string{"T", "o"}, Tokens: []int{1, 1}, Losses: []float64{nan, nan}, Mean: nan, Bits: nan, Uniform: uniform,
			Unit: "character", Step: 7},
		"tokens": {Pieces: []string{"the", "ł", "\n", "\n\n", "🙂"}, Tokens: []int{1, 2, 1, 1, 4}, Losses: []float64{0.5, 5, 1, 0.5, 40},
			Mean: 47 / 9.0, Bits: 47 / (12 * math.Ln2), Uniform: math.Log(1024), Unit: "token", Step: 1234},
		// GPT-2's, which has done no step here (Source).
		"gpt2": {Pieces: []string{"Once", " upon", " a", " time"}, Tokens: []int{1, 1, 1, 1}, Losses: []float64{6.5, 4.25, 0.125, 0.0625},
			Mean: 10.9375 / 4, Bits: 10.9375 / (16 * math.Ln2), Uniform: math.Log(50257), Unit: "token"},
	}
	// Two exchanges, the second of which dropped the first. The characters of
	// the replies take one to four bytes, and a text looks like an event.
	replied := func(text string, tokens int, r Reply) Turn {
		return Turn{Role: chat.Assistant.String(), Text: text, Tokens: tokens, Reply: &r}
	}
	turns := []Turn{
		{Role: chat.User.String(), Text: "What is a prime?\n<img src=x onerror=alert(1)>", Tokens: 21},
		replied("A number, **zażółć** 🙂.", 999, Reply{Reading{New: 25}, 7, chat.Open.String(), 0.034, 50.6}),
		{Role: chat.User.String(), Text: "And <|end|>?", Tokens: 6},
		replied("No\n\nevent: end\ndata: {}", 1, Reply{Reading{New: 12, Held: 1, Dropped: 2}, 8, chat.EndOfTurn.String(), 0.028, 0}),
	}
	streamOf := func(events ...Event) string {
		rec := httptest.NewRecorder()
		stream(rec, func(emit func(Event)) error {
			for _, e := range events {
				emit(e)
			}
			return nil
		})
		return rec.Body.String()
	}
	last := turns[len(turns)-1]
	streams := map[string]string{
		"reply": streamOf(ReplyStart{last.Reply.Reading}, ReplyText{"No"}, ReplyText{"\n\nevent: end\n"}, ReplyText{"zażółć 🙂 \u2028"}, ReplyEnd{last}),
		"error": streamOf(ReplyStart{last.Reply.Reading}, ReplyError{"a reply: the logits are not finite"}),
	}
	var ends []string
	for e := chat.Open; !strings.HasPrefix(e.String(), "Stop("); e++ {
		ends = append(ends, e.String())
	}
	b, err := json.MarshalIndent(struct {
		Fields     [][2]string        `json:"fields"`
		Presets    json.RawMessage    `json:"presets"`
		Needs      map[action][]State `json:"needs"`
		MaxCompare int                `json:"maxCompare"`
		Statuses   map[string]Status  `json:"statuses"`
		Scores     map[string]Score   `json:"scores"`
		Turns      []Turn             `json:"turns"`
		Streams    map[string]string  `json:"streams"`
		Ends       []string           `json:"ends"`
	}{kinds(), json.RawMessage(presets), needs, maxCompare, statuses, scores, turns, streams, ends}, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	file, err := os.ReadFile("testdata/page.json")
	if err != nil {
		t.Fatal(err)
	}
	var got, want any
	if err := json.Unmarshal(file, &got); err != nil {
		t.Fatalf("testdata/page.json: %v", err)
	}
	if err := json.Unmarshal(b, &want); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("testdata/page.json is not what the server sends; it should read\n%s", b)
	}
}

// TestLogic runs the tests of the page's logic, logic.test.mjs, under
// node --test (D2), if Node 20 or later is installed, and skips otherwise.
func TestLogic(t *testing.T) {
	node, err := exec.LookPath("node")
	if err != nil {
		t.Skip("no node: the page's logic is tested with Node 20 or later")
	}
	out, err := exec.Command(node, "--version").Output()
	version := strings.TrimSpace(string(out))
	major, _, _ := strings.Cut(strings.TrimPrefix(version, "v"), ".")
	if n, e := strconv.Atoi(major); err != nil || e != nil || n < 20 {
		t.Skipf("node %q (%v): the page's logic is tested with Node 20 or later", version, err)
	}
	if out, err := exec.Command(node, "--test", "static/logic.test.mjs").CombinedOutput(); err != nil {
		t.Fatalf("node --test static/logic.test.mjs: %v\n%s", err, out)
	}
	t.Logf("node %s: the tests of logic.mjs pass", version)
}
