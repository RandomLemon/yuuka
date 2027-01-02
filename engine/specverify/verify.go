// Package specverify holds the shared greedy speculative verification and
// rollback/replay driver used by every speculative decoding path. It is
// build-tag-free so the root engine loop and the HIP MTP path run one
// correctness-critical algorithm instead of near-verbatim copies.
package specverify

import "fmt"

// Accept compares drafted tokens against the target model's greedy tokens.
// want(i) returns the target's token for draft position i: the anchor token for
// i == 0 and the argmax after draft position i-1 for later positions. It
// returns the number of accepted drafts and the correction token: -1 when the
// whole draft was accepted, otherwise the target token that replaces the first
// rejected draft.
func Accept(drafts []int32, want func(i int) int32) (accepted int, correction int32) {
	correction = -1
	for i := range drafts {
		expected := want(i)
		if expected == drafts[i] {
			accepted++
			continue
		}
		correction = expected
		break
	}
	return accepted, correction
}

// Result is the outcome of one verification cycle.
type Result struct {
	// Emitted holds the tokens committed by the cycle, in order.
	Emitted []int32
	// Accepted is the number of draft tokens the target accepted.
	Accepted int
	// Correction is the target's replacement token, or -1 when every draft was
	// accepted.
	Correction int32
	// Next is the target anchor token for the next cycle.
	Next int32
}

// Verify runs one greedy verification cycle. candidates[i] is the target's
// greedy next token after draft position i (its length must cover every draft
// token; the final entry supplies the next anchor when all drafts are
// accepted). When a draft is rejected, rollback restores the pre-verify state
// and replay reruns the accepted prefix plus correction, returning the next
// anchor token. An empty draft verifies nothing and leaves the anchor unchanged.
func Verify(drafts, candidates []int32, anchor int32,
	rollback func() error, replay func([]int32) (int32, error)) (Result, error) {
	if len(drafts) == 0 {
		return Result{Correction: -1, Next: anchor}, nil
	}
	if len(candidates) < len(drafts) {
		return Result{}, fmt.Errorf("specverify: %d candidates for %d drafts", len(candidates), len(drafts))
	}
	accepted, correction := Accept(drafts, func(i int) int32 {
		if i == 0 {
			return anchor
		}
		return candidates[i-1]
	})
	if accepted == len(drafts) {
		return Result{
			Emitted:    append([]int32(nil), drafts...),
			Accepted:   accepted,
			Correction: correction,
			Next:       candidates[len(drafts)-1],
		}, nil
	}
	if rollback == nil || replay == nil {
		return Result{}, fmt.Errorf("specverify: rollback and replay are required on a rejected draft")
	}
	if err := rollback(); err != nil {
		return Result{}, fmt.Errorf("specverify rollback: %w", err)
	}
	replayTokens := make([]int32, 0, accepted+1)
	replayTokens = append(replayTokens, drafts[:accepted]...)
	replayTokens = append(replayTokens, correction)
	next, err := replay(replayTokens)
	if err != nil {
		return Result{}, fmt.Errorf("specverify replay: %w", err)
	}
	return Result{
		Emitted:    replayTokens,
		Accepted:   accepted,
		Correction: correction,
		Next:       next,
	}, nil
}
