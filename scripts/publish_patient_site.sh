#!/bin/zsh
# Rebuild "Urneuro for Patients" and stage it for Netlify in a clean folder (never the repo, which holds patient
# outputs). Then deploy that folder with the Netlify CLI, or with the command the Netlify connector prints.
#
#   scripts/publish_patient_site.sh            # rebuild + stage + safety scan, prints the folder to deploy
#   scripts/publish_patient_site.sh --deploy   # also runs `netlify deploy --prod --dir <folder>` (Netlify CLI, logged in)
set -euo pipefail
ROOT=${0:A:h:h}
PY=$ROOT/.venv/bin/python
STAGE=${URNEURO_SITE_STAGE:-$HOME/.urneuro_site_stage}
SITE_ID=${URNEURO_NETLIFY_SITE_ID:-9e9af64a-a71d-4e78-a671-b18fbe11b9d3}

echo "1/4 Content and evidence checks"
$PY -c "import sys; sys.path.insert(0,'$ROOT/src'); from urneuro.education import kb; p=kb.problems(); print('\n'.join(p)); sys.exit(1 if p else 0)"

echo "2/4 Building the site"
$PY "$ROOT/scripts/build_patient_site.py" --out "$ROOT/site"

echo "3/4 Staging only the built site in $STAGE"
rm -rf "$STAGE"; mkdir -p "$STAGE"
cp -R "$ROOT/site/." "$STAGE/"
printf '[build]\n  publish = "."\n  command = ""\n' > "$STAGE/netlify.toml"
printf '.netlify\n' > "$STAGE/.gitignore"

echo "4/4 Safety scan (patient codes, local paths, data files)"
if grep -rlE '\b(NM|LC)[0-9]{2}\b|/Users/|rave_data' "$STAGE"/*.html "$STAGE"/assets/*.js "$STAGE"/assets/*.css; then
  echo "STOP: patient codes or local paths found in the files above"; exit 1
fi
if find "$STAGE" \( -name '*.csv' -o -name '*.tsv' -o -name '*.nii*' -o -name '*.mgz' -o -name '*.yaml' -o -name '*.edf' \) | grep -q .; then
  echo "STOP: data files found in the staged site"; exit 1
fi
echo "Clean. Folder to deploy: $STAGE"

if [[ "${1:-}" == "--deploy" ]]; then
  command -v netlify >/dev/null || { echo "Netlify CLI not installed (npm i -g netlify-cli), or deploy via the Netlify connector"; exit 1; }
  netlify deploy --prod --dir "$STAGE" --site "$SITE_ID"
fi
