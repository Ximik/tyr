namespace Tyr.Inference

structure ConsensusConfig where
  historyWindows : Nat := 6
  confirmWindows : Nat := 3
  rollbackTokens : Nat := 2
  freezeAfterSteps : Nat := 4
  mutableTailTokensWhileSpeech : Nat := 6
  deriving Repr

structure ConsensusState where
  cfg : ConsensusConfig := {}
  stableIds : Array UInt32 := #[]
  unstableIds : Array UInt32 := #[]
  history : Array (Array UInt32) := #[]
  lastIds : Array UInt32 := #[]
  unchangedSteps : Nat := 0
  deriving Repr

structure TextDelta where
  stableAppend : String := ""
  unstableText : String := ""
  fullText : String := ""
  deriving Repr

private def commonPrefixLenIds (a b : Array UInt32) : Nat :=
  Id.run do
    let mut i := 0
    while h : i < a.size ∧ i < b.size do
      if a[i]'h.1 == b[i]'h.2 then
        i := i + 1
      else
        break
    i

private def consensusPrefixLastK (hist : Array (Array UInt32)) (k : Nat) : Nat :=
  if h : k = 0 ∨ hist.size < k then
    0
  else
    let first := hist[hist.size - k]'(by omega)
    let rest := hist.extract (hist.size - k + 1) hist.size
    Id.run do
      let mut p := 0
      while hp : p < first.size do
        if rest.all (fun row => row[p]? == some first[p]) then
          p := p + 1
        else
          break
      p

/-- Update consensus state from a fresh token hypothesis.
    Combines:
    - prefix agreement with previous hypothesis
    - k-window token consensus across recent history
    Then emits append-only stable text plus mutable unstable text. -/
def updateWithSignals
    (st : ConsensusState)
    (ids : Array UInt32)
    (speechActive : Bool := true)
    (boundary : Bool := false)
    (decode : Array UInt32 → String)
    : ConsensusState × TextDelta :=
  let hist := st.history.push ids
  let hist0 := hist.extract (hist.size - st.cfg.historyWindows) hist.size
  let lcpPrev := commonPrefixLenIds st.lastIds ids
  let cPrev := lcpPrev - st.cfg.rollbackTokens
  let cHistRaw := consensusPrefixLastK hist0 st.cfg.confirmWindows
  let cHist := cHistRaw - st.cfg.rollbackTokens
  let candidate0 :=
    if hist0.size >= st.cfg.confirmWindows then cHist else cPrev
  let unchanged := if ids == st.lastIds then st.unchangedSteps + 1 else 0
  let freezeCommit :=
    if st.cfg.freezeAfterSteps > 0 && unchanged >= st.cfg.freezeAfterSteps then
      ids.size - st.cfg.rollbackTokens
    else
      0
  let boundaryCommit :=
    if boundary || !speechActive then
      ids.size - st.cfg.rollbackTokens
    else
      0
  let speechCap :=
    if speechActive then
      ids.size - st.cfg.mutableTailTokensWhileSpeech
    else
      ids.size
  let candidate := Nat.min speechCap (Nat.max candidate0 (Nat.max freezeCommit boundaryCommit))
  let oldStableLen := st.stableIds.size
  let anchoredStable := commonPrefixLenIds st.stableIds ids
  let canAdvanceStable := anchoredStable == oldStableLen
  let commitLenRaw := Nat.max oldStableLen candidate
  let commitLen := if canAdvanceStable then commitLenRaw else oldStableLen
  let stableIds :=
    if canAdvanceStable then
      ids.extract 0 commitLen
    else
      st.stableIds
  let unstableIds :=
    if canAdvanceStable then
      if commitLen >= ids.size then #[] else ids.extract commitLen ids.size
    else
      st.unstableIds

  let newStableText := decode stableIds
  let stableAppend :=
    if st.stableIds.size < stableIds.size then
      decode (stableIds.extract st.stableIds.size stableIds.size)
    else
      ""
  let unstableText := decode unstableIds
  let fullText := newStableText ++ unstableText

  let st' : ConsensusState := {
    st with
    stableIds := stableIds
    unstableIds := unstableIds
    history := hist0
    lastIds := ids
    unchangedSteps := unchanged
  }
  (st', { stableAppend, unstableText, fullText })

end Tyr.Inference
