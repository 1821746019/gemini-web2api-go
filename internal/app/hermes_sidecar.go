package app

import (
	"fmt"
	"regexp"
	"strings"
)

// hermesSidecarKind identifies a Hermes cache-parity background fork (skill/memory/combined
// review or /btw side question) that replays the live session snapshot without persisting
// back into the parent's transcript.
type hermesSidecarKind string

const (
	sidecarNone           hermesSidecarKind = ""
	sidecarSkillReview    hermesSidecarKind = "skill_review"
	sidecarMemoryReview   hermesSidecarKind = "memory_review"
	sidecarCombinedReview hermesSidecarKind = "combined_review"
	sidecarSideQuestion   hermesSidecarKind = "side_question"
)

const (
	hermesSkillReviewPrefix    = "Review the conversation above and update the skill library."
	hermesMemoryReviewPrefix   = "Review the conversation above and consider saving to memory if appropriate."
	hermesCombinedReviewPrefix = "Review the conversation above and update two things:"
	hermesSideQuestionPrefix   = "The user asked a quick SIDE question with /btw while the main work continues in the original session."
	hermesSideQuestionNoTools  = "Do NOT call any tools — they are disabled for this side question."
	hermesSideQuestionSplit    = "\n\nSide question:"
	hermesRefineFocusSplit     = "\n\nThe user explicitly requested this review with the following focus — prioritize it over the general instructions above:\n"

	sidecarHashLen       = 16
	sidecarHashesMaxCols = 120 // fits comfortably inside VARCHAR(128)
)

// Matches the full Hermes background_review.py tool restriction line for both skill-only
// and memory+skill reviews, anchored at line start and excluding trailing \r so CRLF
// payloads never inject bare CRs or rewrite inline quotes.
var (
	hermesReviewRestrictRe = regexp.MustCompile(
		`(?im)^You can only call ((?:memory and )?skill) management tools\. Other tools will be denied at runtime[^\r\n]*\r?$`,
	)
	hermesExtraToolsRe = regexp.MustCompile(` Exception — these configured tools are also allowed:[^\r\n]*`)
)

// detectHermesSidecar inspects a single-message user continuation delta and returns its
// Hermes sidecar kind, or sidecarNone for ordinary user turns.
// Requiring both the exact prompt prefix and the runtime tool-restriction marker prevents
// ordinary user quotes from false-triggering sidecar handling.
func detectHermesSidecar(delta []map[string]interface{}) hermesSidecarKind {
	if len(delta) != 1 {
		return sidecarNone
	}
	role := getStr(delta[0], "role")
	if role != "user" && role != "" {
		return sidecarNone
	}
	text := normalizeUserForPrefix(contentToString(delta[0]["content"]))
	switch {
	case strings.HasPrefix(text, hermesSkillReviewPrefix) && hermesReviewRestrictRe.MatchString(text):
		return sidecarSkillReview
	case strings.HasPrefix(text, hermesMemoryReviewPrefix) && hermesReviewRestrictRe.MatchString(text):
		return sidecarMemoryReview
	case strings.HasPrefix(text, hermesCombinedReviewPrefix) && hermesReviewRestrictRe.MatchString(text):
		return sidecarCombinedReview
	case strings.HasPrefix(text, hermesSideQuestionPrefix) &&
		strings.Contains(text, hermesSideQuestionNoTools) &&
		strings.Contains(text, hermesSideQuestionSplit):
		return sidecarSideQuestion
	default:
		return sidecarNone
	}
}

// isOrphanedMultiTurnSidecar detects a multi-message continuation delta containing a
// Hermes sidecar prompt before its final message (e.g. rev2 arriving after K_rev1 was
// lost to server restart or invalidated by an interleaved /btw, even when scanning back
// to an older archived anchor). Such an orphaned sidecar must never hijack or branch
// a main-thread session.
func isOrphanedMultiTurnSidecar(delta []map[string]interface{}) bool {
	for i := 0; i < len(delta)-1; i++ {
		if detectHermesSidecar(delta[i:i+1]) != sidecarNone {
			return true
		}
	}
	return false
}

// rewriteHermesSidecarPrompt wraps a Hermes sidecar prompt in explicit <hermes_sidecar>
// tags and scopes its temporary tool restriction so normal tools remain available once
// the main conversation resumes.
//
// If the exact static template (excluding dynamic /refine focus or /btw question) was
// already sent earlier in this web session (recorded in prevHashes), it emits a compact
// trigger referencing the earlier <hermes_sidecar> block while preserving any dynamic
// focus or side question verbatim.
func rewriteHermesSidecarPrompt(kind hermesSidecarKind, prompt, prevHashes string) (string, string) {
	if kind == sidecarSideQuestion {
		return rewriteSideQuestionPrompt(prompt, prevHashes)
	}
	return rewriteReviewSidecarPrompt(kind, prompt, prevHashes)
}

func rewriteReviewSidecarPrompt(kind hermesSidecarKind, prompt, prevHashes string) (string, string) {
	norm := normalizeUserForPrefix(prompt)
	staticPart, focusPart := splitRefineFocus(norm)
	sig := sidecarTemplateHash(kind, staticPart)
	if sidecarHashesContain(prevHashes, sig) {
		var b strings.Builder
		fmt.Fprintf(&b, "<hermes_sidecar kind=%q>\n", string(kind))
		fmt.Fprintf(&b, "Run another background %s pass covering the new turns since the previous <hermes_sidecar kind=%q>. ", string(kind), string(kind))
		fmt.Fprintf(&b, "Follow the exact same general rules and temporary tool restrictions from that earlier <hermes_sidecar kind=%q> (including any allowed extra tools stated there), ignoring any one-off focus from earlier reviews. ", string(kind))
		b.WriteString("Normal tools remain available again once this pass finishes.")
		if focusPart != "" {
			b.WriteString(hermesRefineFocusSplit)
			b.WriteString(focusPart)
		}
		b.WriteString("\n</hermes_sidecar>")
		return b.String(), prevHashes
	}
	rewritten := replaceLastReviewRestriction(prompt, kind)
	return fmt.Sprintf("<hermes_sidecar kind=%q>\n%s\n</hermes_sidecar>", string(kind), rewritten), sidecarHashesSet(prevHashes, kind, sig)
}

// replaceLastReviewRestriction rewrites only the final runtime tool-restriction trailer
// appended by Hermes, leaving any quoted restriction text inside a /refine focus untouched.
func replaceLastReviewRestriction(prompt string, kind hermesSidecarKind) string {
	locs := hermesReviewRestrictRe.FindAllStringIndex(prompt, -1)
	if len(locs) == 0 {
		return prompt
	}
	last := locs[len(locs)-1]
	match := strings.TrimRight(prompt[last[0]:last[1]], "\r")
	sub := hermesReviewRestrictRe.FindStringSubmatch(match)
	scope := "skill"
	if len(sub) > 1 && sub[1] != "" {
		scope = strings.ToLower(sub[1])
	}
	extra := strings.TrimRight(hermesExtraToolsRe.FindString(match), "\r")
	replacement := fmt.Sprintf(
		"During this <hermes_sidecar kind=%q> pass ONLY, you can only call %s management tools (other tools are temporarily disabled for this pass).%s Once this pass finishes and the main user conversation resumes outside <hermes_sidecar>, all normal tools are immediately available again.",
		string(kind), scope, extra,
	)
	return prompt[:last[0]] + replacement + prompt[last[1]:]
}

func rewriteSideQuestionPrompt(prompt, prevHashes string) (string, string) {
	norm := normalizeUserForPrefix(prompt)
	idx := strings.Index(norm, hermesSideQuestionSplit)
	if idx < 0 {
		return fmt.Sprintf("<hermes_sidecar kind=%q>\n%s\n</hermes_sidecar>", string(sidecarSideQuestion), prompt), prevHashes
	}
	staticHead := strings.TrimSpace(norm[:idx])
	questionTail := norm[idx:] // keeps "\n\nSide question: ..."
	sig := sidecarTemplateHash(sidecarSideQuestion, staticHead)
	if sidecarHashesContain(prevHashes, sig) {
		return fmt.Sprintf(
			"<hermes_sidecar kind=%q>\nAnswer the /btw side question below following the exact same rules and temporary no-tools restriction from the earlier <hermes_sidecar kind=%q>. Normal tools remain available again once the main conversation resumes.%s\n</hermes_sidecar>",
			string(sidecarSideQuestion), string(sidecarSideQuestion), questionTail,
		), prevHashes
	}
	scopedNoTools := fmt.Sprintf(
		"During this <hermes_sidecar kind=%q> pass ONLY, do NOT call any tools — they are temporarily disabled for this side question. Normal tools are immediately available again once the main user conversation resumes outside <hermes_sidecar>.",
		string(sidecarSideQuestion),
	)
	rewritten := strings.Replace(prompt, hermesSideQuestionNoTools, scopedNoTools, 1)
	return fmt.Sprintf("<hermes_sidecar kind=%q>\n%s\n</hermes_sidecar>", string(sidecarSideQuestion), rewritten), sidecarHashesSet(prevHashes, sidecarSideQuestion, sig)
}

// splitRefineFocus splits a Hermes review prompt into its static template + tool-restriction
// tail (used for deduplication hashing) and any dynamic /refine focus text.
// Uses the last tool-restriction match so a /refine focus quoting that line is preserved intact.
func splitRefineFocus(normPrompt string) (staticForHash, focus string) {
	idx := strings.Index(normPrompt, hermesRefineFocusSplit)
	if idx < 0 {
		return normPrompt, ""
	}
	before := normPrompt[:idx]
	rest := normPrompt[idx+len(hermesRefineFocusSplit):]
	// The real runtime tool-restriction trailer sits at the very end after "\n\nYou can only call ...".
	locs := hermesReviewRestrictRe.FindAllStringIndex(rest, -1)
	if len(locs) == 0 {
		return before, strings.TrimSpace(rest)
	}
	last := locs[len(locs)-1]
	focusText := strings.TrimSpace(rest[:last[0]])
	restrictTail := strings.TrimSpace(rest[last[0]:])
	return strings.TrimSpace(before) + "\n\n" + restrictTail, focusText
}

func sidecarKindCode(kind hermesSidecarKind) string {
	switch kind {
	case sidecarSkillReview:
		return "s"
	case sidecarMemoryReview:
		return "m"
	case sidecarCombinedReview:
		return "c"
	case sidecarSideQuestion:
		return "q"
	default:
		return "x"
	}
}

func sidecarTemplateHash(kind hermesSidecarKind, staticBody string) string {
	full := hashStr(string(kind) + "\n" + strings.TrimSpace(staticBody))
	if len(full) > sidecarHashLen {
		full = full[:sidecarHashLen]
	}
	return sidecarKindCode(kind) + ":" + full
}

func sidecarHashesContain(stored, sig string) bool {
	if stored == "" || sig == "" {
		return false
	}
	for _, part := range strings.Split(stored, ",") {
		if strings.TrimSpace(part) == sig {
			return true
		}
	}
	return false
}

// sidecarHashesSet replaces the active template hash for the given kind so flipping
// extra_tools or memory-vs-skill permissions never matches a superseded earlier pass.
func sidecarHashesSet(stored string, kind hermesSidecarKind, sig string) string {
	if sig == "" {
		return stored
	}
	prefix := sidecarKindCode(kind) + ":"
	var parts []string
	for _, p := range strings.Split(stored, ",") {
		p = strings.TrimSpace(p)
		if p == "" || strings.HasPrefix(p, prefix) || !strings.Contains(p, ":") {
			// Replace same-kind entry and drop legacy unprefixed hashes on write.
			continue
		}
		parts = append(parts, p)
	}
	parts = append(parts, sig)
	for len(parts) > 1 && len(strings.Join(parts, ",")) > sidecarHashesMaxCols {
		parts = parts[1:]
	}
	return strings.Join(parts, ",")
}

// sidecarCloseToken encodes how the most recent sidecar pass ended so the next main-thread
// user message can deterministically close the sidecar scope even if Hermes hard-interrupted
// the review right after a tool_call turn.
func sidecarCloseToken(kind hermesSidecarKind, endedWithToolCalls bool) string {
	if kind == sidecarNone {
		kind = sidecarSkillReview
	}
	if endedWithToolCalls {
		return string(kind) + ":tool_pending"
	}
	return string(kind) + ":done"
}

// sidecarResumeNotice returns a short deterministic closing notice prepended once to the
// first main-conversation user turn after a sidecar pass.
func sidecarResumeNotice(token string) string {
	token = strings.TrimSpace(token)
	if token == "" {
		return ""
	}
	kind, status, _ := strings.Cut(token, ":")
	if kind == "" {
		kind = string(sidecarSkillReview)
	}
	if status == "tool_pending" {
		return fmt.Sprintf(
			"[System: The previous <hermes_sidecar kind=%q> pass ended early (any pending review tool calls were already handled or stopped by the client). Normal main conversation resumes below — all standard tools are available again.]",
			kind,
		)
	}
	return fmt.Sprintf(
		"[System: The previous <hermes_sidecar kind=%q> pass is complete. Normal main conversation resumes below — all standard tools are available again.]",
		kind,
	)
}
