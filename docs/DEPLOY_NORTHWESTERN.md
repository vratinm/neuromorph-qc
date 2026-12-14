# Running Urneuro as one product: public patient site + clinician app on Northwestern systems

```
   Public internet                                   Northwestern network (VPN)
 ┌──────────────────────────────┐    "Clinicians"   ┌──────────────────────────────────────────┐
 │ urneuro-patients.netlify.app │ ───── link ─────▶ │ Northwestern-managed server               │
 │ Urneuro for Patients          │                   │  Urneuro app (Streamlit) behind HTTPS     │
 │ static pages, no patient data │ ◀──── link ────── │  VPN ranges + NetID sign-in (Duo)         │
 └──────────────────────────────┘ "Public website"  │  patient MRI / electrodes stay here       │
                                                     └──────────────────────────────────────────┘
```

Patient data never goes to Netlify. The two halves only link to each other.

## 1. Public patient site (Netlify) — done
- Build and stage: `scripts/publish_patient_site.sh` (content checks, build, clean staging folder, patient-data scan).
- Deploy the staged folder (`~/.urneuro_site_stage`) with the Netlify CLI (`--deploy`) or the Netlify connector.
- Once the clinician server has an address, rebuild with
  `URNEURO_CLINICIAN_URL=https://<server>/ scripts/publish_patient_site.sh` so the Clinicians page links to it.
- Visibility: currently behind Netlify team login. Making it public is a Netlify access setting (see the open
  decisions in docs/EDUCATION_MODULE_REPORT.md).

## 2. Clinician app (Northwestern server) — needs Northwestern IT
After IT approves a server (see docs/NU_IT_REQUEST.md):

1. Copy the repository (not the outputs/ folder) to the server; create the virtual environment and install with
   `pip install -e ".[access]"`.
2. Put FreeSurfer reconstructions and electrode files on the server's approved storage; point
   `config.local.yaml` at them.
3. Fill `.streamlit/secrets.toml` from `.streamlit/secrets.toml.example` with the registration IT issues.
4. In `config.local.yaml` switch on access control:
   ```yaml
   access:
     require_network: true
     allowed_networks: ["<VPN pools from IT>"]
     require_login: true
     allowed_users: ["netid@northwestern.edu"]
   ```
5. Run behind IT's HTTPS front end (reverse proxy) that passes the client address; Streamlit listens on
   `127.0.0.1:8501` behind it. Keep `server.address = "127.0.0.1"` in `.streamlit/config.toml`.
6. Run as a service (systemd on Linux) so it restarts on reboot:
   ```ini
   [Service]
   WorkingDirectory=/opt/urneuro
   ExecStart=/opt/urneuro/.venv/bin/streamlit run app.py --server.headless true --server.port 8501
   Restart=on-failure
   ```
7. Check: off the VPN you see "Connect to the Northwestern VPN"; on the VPN you get the NetID sign-in; after sign-in
   the clinician pages open and `review_state/access_log.csv` records it.

## 3. Linking the two
- Public site → clinician app: `URNEURO_CLINICIAN_URL` at build time (step 1).
- Clinician app → public site: `project.public_site_url` in config.yaml (already set to the Netlify address); it
  appears as "Public patient website" in the Urneuro for Patients menu.
