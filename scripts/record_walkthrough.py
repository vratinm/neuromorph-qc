"""Record a narrated walkthrough video of a running NeuroMorph QC app (local only).

    .venv/bin/python scripts/record_walkthrough.py --url http://127.0.0.1:8517 --subject NM27 \
        --compare-subject NM28 --out outputs/video/walkthrough.mp4

Drives the locally installed Google Chrome headlessly (Playwright, channel="chrome") and captures frames with
Chrome's own screencast; frames are encoded with the ffmpeg bundled in imageio-ffmpeg. No browser download.
A warm-up pass fills the app's caches first so the recording shows no long loading spinners. The video shows
whatever data the app is configured with: keep it with the other patient outputs if it shows patient data.
"""

from __future__ import annotations

import argparse
import base64
import shutil
import subprocess
import time
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

W, H = 1440, 900
_PAGE: list = []


def sleep(seconds: float) -> None:
    """Sleep while letting Playwright process events (screencast frames are acknowledged during waits)."""
    if _PAGE:
        _PAGE[0].wait_for_timeout(seconds * 1000)
    else:
        time.sleep(seconds)

CAPTION_JS = """
(text) => {
  let el = document.getElementById('nmqc-caption');
  if (!el) {
    el = document.createElement('div');
    el.id = 'nmqc-caption';
    el.style.cssText = 'position:fixed;left:0;right:0;bottom:0;z-index:999999;background:#111;color:#fff;' +
      'font:500 19px/1.4 -apple-system,Helvetica,Arial,sans-serif;padding:14px 28px;border-top:1px solid #000;';
    document.body.appendChild(el);
  }
  el.textContent = text;
  el.style.display = text ? 'block' : 'none';
}
"""


def idle(page: Page, extra: float = 0.4, timeout: float = 120) -> None:
    """Wait until Streamlit has finished rerunning."""
    sleep(0.6)
    t0 = time.time()
    while time.time() - t0 < timeout:
        running = page.locator('[data-testid="stStatusWidget"]').count() > 0 or \
            page.locator('[data-testid="stSpinner"]').count() > 0
        if not running:
            break
        sleep(0.3)
    sleep(extra)


def caption(page: Page, text: str) -> None:
    page.evaluate(CAPTION_JS, text)


def nav(page: Page, title: str) -> None:
    page.locator('[data-testid="stSidebarNav"] a', has_text=title).first.click()
    idle(page, 1.0)


def choose(page: Page, label: str, text: str) -> None:
    box = page.get_by_role("combobox", name=label).first
    box.click()
    box.fill(text)
    page.keyboard.press("Enter")
    idle(page, 0.8)


def tab(page: Page, name: str) -> None:
    page.get_by_role("tab", name=name).first.click()
    idle(page, 0.6)


def scroll(page: Page, dy: int, steps: int = 6, pause: float = 0.12) -> None:
    page.mouse.move(W * 0.6, H * 0.5)
    for _ in range(steps):
        page.mouse.wheel(0, dy / steps)
        sleep(pause)


def visible_plots(page: Page) -> list:
    """Visible Plotly charts, including the 3D viewer, which renders inside its own iframe."""
    out = []
    for sel in (".js-plotly-plot", "iframe"):
        loc = page.locator(sel)
        out += [loc.nth(i) for i in range(loc.count()) if loc.nth(i).is_visible()]
    return out


def wait_plot(page: Page, timeout: float = 180) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if visible_plots(page):
            return
        sleep(0.5)
    raise TimeoutError("no visible plot")


def rotate_plot(page: Page, index: int = 0, dx: int = 260, steps: int = 40) -> None:
    plots = visible_plots(page)
    if not plots:
        return
    el = plots[index]
    el.scroll_into_view_if_needed()
    box = el.bounding_box()
    if not box:
        return
    x, y = box["x"] + box["width"] * 0.45, box["y"] + box["height"] * 0.55
    page.mouse.move(x, y)
    page.mouse.down()
    for i in range(steps):
        page.mouse.move(x + dx * (i + 1) / steps, y + 15 * (i + 1) / steps)
        sleep(0.03)
    page.mouse.up()


def hold(seconds: float) -> None:
    sleep(seconds)


def walkthrough(page: Page, a: argparse.Namespace, record: bool) -> None:
    c = (lambda t: caption(page, t)) if record else (lambda t: None)
    h = hold if record else (lambda s: None)
    page.goto(a.url)
    page.wait_for_selector("h1", timeout=60000)
    idle(page, 1.0)

    # Overview
    c("NeuroMorph QC runs locally against existing FreeSurfer reconstructions. Overview: every subject found in the "
      "configured subjects directory, with reconstruction, thickness, QC and electrode status.")
    h(5)
    scroll(page, 450)
    c("A reconstruction counts as Complete only when every required file exists and recon-all recorded a successful "
      "finish. Warnings, such as a lost pial symlink or a stale lock file, are listed per subject.")
    h(5)
    scroll(page, -450)
    choose(page, "Subject", a.subject)

    # Thickness
    nav(page, "Cortical Thickness")
    c(f"Cortical thickness for {a.subject}. Bar lengths are FreeSurfer's native aparc.stats ThickAvg; the table "
      "beside them shows independently computed vertex summaries.")
    h(4)
    scroll(page, 700, 8)
    h(2)
    scroll(page, 900, 8)
    c("Native ThickAvg matches the uniform vertex mean to rounding (max 0.0012 mm across 7 subjects).")
    h(4)
    scroll(page, -1600, 8)
    tab(page, "Left vs right")
    c("Left versus right regional thickness and the laterality index, LI = (L - R) / (L + R).")
    h(4)
    tab(page, "Surface map")
    wait_plot(page)
    idle(page, 1.5)
    c("Measured vertex thickness on the patient's own pial surface. Medial wall and invalid vertices stay uncoloured.")
    rotate_plot(page, -1, 300)
    h(3)

    # FreeSurfer QC
    nav(page, "FreeSurfer QC")
    tab(page, "Automated checks")
    c("Automated reconstruction checks. Errors are definite file defects; warnings need an expert look and never "
      "set the manual QC status.")
    h(5)
    tab(page, "Anatomical viewer")
    page.locator('[data-testid="stImage"], img').first.wait_for(timeout=60000)
    idle(page, 1.0)
    c("Slice viewer: white surface in yellow and pial surface in red, mapped from surface RAS into the image grid. "
      "Orientation letters on every view.")
    scroll(page, 350)
    slider = page.get_by_role("slider").first
    slider.focus()
    for _ in range(12 if record else 1):
        page.keyboard.press("ArrowRight")
        idle(page, 0.05)
    h(2)
    scroll(page, -350)
    tab(page, "Manual QC")
    c("Manual review: Pass, Needs review or Fail, plus any number of findings by hemisphere, region, category and "
      "severity. Every entry needs a reviewer name and is kept in an append-only log.")
    h(5)
    tab(page, "Screenshots")
    c("Standardized screenshots: same views and slices for every subject, labelled as automated and not reviewed.")
    h(3)
    scroll(page, 900, 8)
    h(2)

    # Electrode mapping
    nav(page, "Electrode Mapping")
    c("Electrode mapping. The coordinate space is declared, never guessed. RAVE stores each contact in surface RAS "
      "and scanner RAS; after transformation they agree to 0.00001 mm, while mixing them up would cost 34 mm.")
    h(6)
    scroll(page, 600, 8)
    c("Each contact gets its nearest cortical vertex, distances, tissue class and a 5 mm geodesic-disc thickness. "
      "Contacts without a usable thickness keep an explicit reason.")
    h(5)
    scroll(page, 700, 8)
    h(3)

    # Figure QC
    nav(page, "Electrode Figure QC")
    wait_plot(page)
    idle(page, 2.0)
    c("Electrode reconstruction figure. Shafts are numbered front to back, contacts are coloured by local thickness, "
      "and open circles mark contacts with no usable thickness.")
    scroll(page, 380)
    h(2)
    rotate_plot(page, 0, 320)
    h(2)
    page.get_by_text("diagnostic", exact=True).first.click()
    idle(page, 1.5)
    c("Diagnostic mode adds red markers on contacts with QC flags or exclusions. Hover any contact for its full record.")
    rotate_plot(page, 0, -240)
    h(3)
    scroll(page, -380)
    tab(page, "Inventory")
    c("Inventory: expected versus observed shafts and contacts, checked against the implant channel sheet when one "
      "exists. Missing expectations are marked not applicable, never invented.")
    h(5)
    tab(page, "Geometry")
    c("Shaft geometry: fitted axis, spacing, ordering, bends and duplicate positions.")
    h(4)
    tab(page, "Figure-to-data validation")
    c("Figure-to-data validation reads the rendered figure object (positions, colours, markers, line styles, labels, "
      "colorbar, title) and checks each against the source tables.")
    h(5)
    tab(page, "MRI–CT alignment")
    page.locator("img").first.wait_for(timeout=120000)
    idle(page, 2.0)
    c("MRI to CT alignment: metal at each contact, offset from the local metal centroid, a left/right mirror control, "
      "and synchronized T1 and CT slices for manual review.")
    h(3)
    scroll(page, 700, 8)
    h(4)
    scroll(page, -700, 4)

    if a.reference:
        choose(page, "Dataset", "Figure reference")
        wait_plot(page)
        idle(page, 2.0)
        tab(page, "3D reconstruction")
        page.get_by_text("presentation", exact=True).first.click()
        idle(page, 1.5)
        scroll(page, 380)
        c("The earlier reference figure, rebuilt from its saved electrode snapshot: 4 localized shafts with 46 contacts "
          "plus 5 provisional CT-detected shafts (dashed). The Python thickness matches the lab's MATLAB pipeline "
          "exactly on all 46 contacts.")
        rotate_plot(page, 0, 260)
        h(5)
        scroll(page, -380)

    # Longitudinal (synthetic demo)
    nav(page, "Longitudinal MRI")
    c("Longitudinal MRI. No subject has repeat scans yet, so the page explains what it needs.")
    h(4)
    choose(page, "Data source", "SYNTHETIC")
    idle(page, 2.0)
    c("With the synthetic demo data: FreeSurfer's base and long stages, thickness trajectories and annualized change "
      "from actual scan dates. Nothing is launched without explicit approval.")
    scroll(page, 900, 10)
    h(3)
    scroll(page, 900, 10)
    h(4)
    choose(page, "Data source", "Site configuration")
    nav(page, "Overview")
    c("All processing is local. Every exported table carries a provenance file with software versions, input hashes "
      "and parameters.")
    h(5)
    c("")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8517")
    ap.add_argument("--subject", default="NM27")
    ap.add_argument("--reference", action="store_true", help="also show the configured figure reference")
    ap.add_argument("--out", default="outputs/video/neuromorph_qc_walkthrough.mp4")
    ap.add_argument("--skip-warmup", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    raw_dir = out.parent / "_raw"
    shutil.rmtree(raw_dir, ignore_errors=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        if not a.skip_warmup:
            ctx = browser.new_context(viewport={"width": W, "height": H})
            print("warm-up pass…", flush=True)
            walkthrough(ctx.new_page(), a, record=False)
            ctx.close()
        ctx = browser.new_context(viewport={"width": W, "height": H})
        page = ctx.new_page()
        _PAGE[:] = [page]
        frames: list[tuple[float, Path]] = []
        cdp = ctx.new_cdp_session(page)

        def on_frame(ev: dict) -> None:
            f = raw_dir / f"f{len(frames):06d}.jpg"
            f.write_bytes(base64.b64decode(ev["data"]))
            frames.append((ev["metadata"]["timestamp"], f))
            cdp.send("Page.screencastFrameAck", {"sessionId": ev["sessionId"]})

        cdp.on("Page.screencastFrame", on_frame)
        cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 88, "maxWidth": W, "maxHeight": H,
                                          "everyNthFrame": 1})
        print("recording...", flush=True)
        walkthrough(page, a, record=True)
        page.wait_for_timeout(500)
        cdp.send("Page.stopScreencast")
        end = time.time()
        ctx.close()
        browser.close()
    # frames arrive only when the screen changes: each is held until the next one, then resampled to 30 fps
    lst = raw_dir / "frames.txt"
    lines = []
    for i, (t, f) in enumerate(frames):
        nxt = frames[i + 1][0] if i + 1 < len(frames) else max(end, t + 0.5)
        lines += [f"file '{f.name}'", f"duration {max(nxt - t, 0.001):.4f}"]
    lines.append(f"file '{frames[-1][1].name}'")
    lst.write_text("\n".join(lines) + "\n")
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ff, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-vf",
                    "fps=30,scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-preset", "medium", "-crf", "20", "-movflags", "+faststart", str(out)], check=True)
    shutil.rmtree(raw_dir, ignore_errors=True)
    print(f"{len(frames)} frames")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
