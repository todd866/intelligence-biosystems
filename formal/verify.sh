#!/usr/bin/env bash
# Verifies the biosystems/3_intelligence formal layer in pure Lean 4 stdlib (no Mathlib, no lake).
set -euo pipefail

cd "$(dirname "$0")"

LEAN="${LEAN:-$HOME/.elan/bin/lean}"
FILES=(Intelligence.lean)

fail() { echo "FAIL: $*" >&2; exit 1; }

[ -x "$LEAN" ] || fail "Lean not found at $LEAN"
echo "toolchain: $("$LEAN" --version)"

for f in *.lean; do
  if grep -nE '(^|[^A-Za-z_])sorry([^A-Za-z_]|$)|(^|[^A-Za-z_])admit([^A-Za-z_]|$)' "$f"; then
    fail "$f contains an unproved placeholder"
  fi
  if grep -nE '^[[:space:]]*(private[[:space:]]+|protected[[:space:]]+|public[[:space:]]+|noncomputable[[:space:]]+)*axiom[[:space:]]' "$f"; then
    fail "$f declares an axiom"
  fi
  if grep -nE '(^|[^A-Za-z_])native_decide([^A-Za-z_]|$)' "$f"; then
    fail "$f uses native_decide"
  fi
done
echo "check: no placeholders, no user-declared axioms, no native_decide"

LOG=""
for f in "${FILES[@]}"; do
  [ -f "$f" ] || fail "missing $f"
  echo "compile: $f"
  if ! part="$("$LEAN" "$f" 2>&1)"; then
    printf '%s\n' "$part"
    fail "$f does not compile"
  fi
  printf '%s\n' "$part"
  LOG+="$part"$'\n'
done

expected="$(cat "${FILES[@]}" | grep -c '^#print axioms ')"
[ "$expected" -gt 0 ] || fail "no #print axioms audits found"
LOG_FILE="$(mktemp)"
printf '%s\n' "$LOG" > "$LOG_FILE"
/usr/bin/python3 - "$LOG_FILE" "$expected" <<'PY' || { rm -f "$LOG_FILE"; fail "axiom audit failed"; }
import re, sys
text = open(sys.argv[1]).read()
expected = int(sys.argv[2])
unwrapped = re.sub(r"\n\s+", " ", text)
allowed = {"propext", "Classical.choice", "Quot.sound"}
audits = re.findall(r"^'[^']+'\s+(does not depend on any axioms|depends on axioms:\s*\[[^\]]+\])", unwrapped, re.M)
assert len(audits) == expected, f"expected {expected} audits, parsed {len(audits)}"
for a in audits:
    if a != "does not depend on any axioms":
        inside = a.split("[", 1)[1].rsplit("]", 1)[0]
        names = {x.strip() for x in inside.split(",") if x.strip()}
        bad = names - allowed
        assert not bad, f"forbidden axioms: {bad}"
print(f"axiom audit: {len(audits)}/{expected} theorems use only propext, Classical.choice, Quot.sound")
PY
rm -f "$LOG_FILE"
echo "OK: 3_intelligence formal layer verified cleanly"
