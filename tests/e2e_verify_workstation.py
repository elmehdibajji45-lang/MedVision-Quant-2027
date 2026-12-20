"""
End-to-End Integration Verification & Workstation Screenshot Capture.
Starts FastAPI (port 8000) and Next.js production server (port 3000) in-process,
exercises all 5 Clinical Workspaces, AI Copilot Drawer, and .STL/PDF exports via
headless Chromium (Playwright), asserts zero console/page errors, and saves crisp
screenshots to `academic/figures/` for the academic report and presentation.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import httpx
from playwright.sync_api import sync_playwright

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"
FIGURES_DIR = ROOT_DIR / "academic" / "figures"
VENV_PYTHON = ROOT_DIR / ".venv" / "Scripts" / "python.exe"


def wait_for_url(url: str, timeout_s: float = 90.0) -> None:
    deadline = time.time() + timeout_s
    last_err: Exception | str | None = None
    while time.time() < deadline:
        try:
            r = httpx.get(url, trust_env=False, timeout=1.5)
            if r.status_code < 500:
                return
            last_err = f"HTTP {r.status_code}"
        except Exception as exc:
            last_err = exc
        time.sleep(0.5)
    raise TimeoutError(f"Timed out waiting for {url} (last_err={last_err!r})")


def _kill_proc_tree(proc: subprocess.Popen[bytes] | subprocess.Popen[str]) -> None:
    try:
        proc.kill()
        if sys.platform == "win32" and proc.pid:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=4,
                check=False,
            )
        proc.wait(timeout=3)
    except Exception:
        pass


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    backend_log_path = FIGURES_DIR / "_e2e_backend.log"
    frontend_log_path = FIGURES_DIR / "_e2e_frontend.log"
    b_log_f = open(backend_log_path, "w", encoding="utf-8")
    f_log_f = open(frontend_log_path, "w", encoding="utf-8")

    next_bin = FRONTEND_DIR / "node_modules" / "next" / "dist" / "bin" / "next"
    backend_proc = subprocess.Popen(
        [str(VENV_PYTHON), "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=str(ROOT_DIR),
        stdout=b_log_f,
        stderr=subprocess.STDOUT,
    )
    frontend_proc = subprocess.Popen(
        ["node", str(next_bin), "start", "-H", "127.0.0.1", "-p", "3000"],
        cwd=str(FRONTEND_DIR),
        stdout=f_log_f,
        stderr=subprocess.STDOUT,
    )

    try:
        wait_for_url("http://127.0.0.1:8000/api/health", timeout_s=90.0)
        wait_for_url("http://127.0.0.1:3000", timeout_s=60.0)

        console_errors: list[str] = []
        page_errors: list[str] = []

        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                args=["--enable-webgl", "--use-gl=angle", "--use-angle=swiftshader"],
            )
            context = browser.new_context(viewport={"width": 1440, "height": 900})
            page = context.new_page()

            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda exc: page_errors.append(str(exc)))
            failed_urls: list[str] = []
            page.on("response", lambda r: failed_urls.append(f"{r.status} {r.url}") if r.status >= 400 else None)
            page.on("requestfailed", lambda req: failed_urls.append(f"FAILED {req.url} ({req.failure})"))

            try:
                page.goto("http://127.0.0.1:3000", wait_until="networkidle")
                # Wait for auto-segmentation radiomics & slices + Three.js canvas to populate
                page.wait_for_selector("text=100% OFFLINE", timeout=25000)
                page.wait_for_selector("text=cm³", timeout=45000)
                page.wait_for_selector("canvas", timeout=45000)
                time.sleep(1.5)
                page.screenshot(path=str(FIGURES_DIR / "ui_workspace1_mpr_3d.png"), full_page=False)
                print("[E2E] Workspace 1 (MPR & 3D) verified + screenshot saved.")

                # Also verify CT Cranial/Bone 3D and Chest X-Ray 2D modality switching
                sel = page.get_by_label("Active Clinical Study")
                sel.select_option("1.2.826.0.1.3680043.2027.2001")
                page.wait_for_selector("text=ct_bone_3d", timeout=25000)
                page.wait_for_selector("text=170.623 cm³", timeout=25000)
                page.wait_for_selector("text=tris", timeout=25000)
                page.wait_for_selector("text=Extracting Taubin-smoothed", state="hidden", timeout=20000)
                page.wait_for_selector("canvas", timeout=25000)
                time.sleep(1.5)
                page.screenshot(path=str(FIGURES_DIR / "ui_workspace1_ct_bone.png"), full_page=False)

                sel.select_option("1.2.826.0.1.3680043.2027.3001")
                page.wait_for_selector("text=Cardiothoracic Ratio", timeout=35000)
                time.sleep(0.8)
                page.screenshot(path=str(FIGURES_DIR / "ui_workspace1_cxr_gradcam.png"), full_page=False)

                # Switch back to Brain MRI T0 for Digital Twin / XAI / Longitudinal
                sel.select_option("1.2.826.0.1.3680043.2027.1001")
                page.wait_for_selector("text=adaptive_dual_pass", timeout=25000)
                time.sleep(0.6)

                # Workspace 2 — 4D Digital Twin
                page.get_by_role("button", name="4D Digital Twin").click()
                page.wait_for_selector("text=What-If Therapy Control Deck", timeout=20000)
                page.wait_for_selector("text=CPU Solved in", timeout=25000)
                time.sleep(1.2)
                page.screenshot(path=str(FIGURES_DIR / "ui_workspace2_digital_twin.png"), full_page=False)
                print("[E2E] Workspace 2 (4D Digital Twin) verified + screenshot saved.")

                # Workspace 3 — Healthy Twin XAI
                page.get_by_role("button", name="Healthy Twin XAI").click()
                page.wait_for_selector("text=Causal Drop ΔP", timeout=20000)
                page.wait_for_selector("text=ORIGINAL (P=", timeout=35000)
                time.sleep(1.2)
                page.screenshot(path=str(FIGURES_DIR / "ui_workspace3_counterfactual_xai.png"), full_page=False)
                print("[E2E] Workspace 3 (Counterfactual Healthy Twin XAI) verified + screenshot saved.")

                # Workspace 4 — Quantization Lab
                page.get_by_role("button", name="Quantization Lab").click()
                page.wait_for_selector("text=Adaptive Dual-Pass Quantization Lab", timeout=20000)
                page.wait_for_selector("text=Latency Speedup", timeout=20000)
                time.sleep(1.2)
                page.screenshot(path=str(FIGURES_DIR / "ui_workspace4_quantization_lab.png"), full_page=False)
                print("[E2E] Workspace 4 (Quantization Lab) verified + screenshot saved.")

                # Workspace 5 — 4D Longitudinal
                page.get_by_role("button", name="4D Longitudinal").click()
                page.wait_for_selector("text=RECIST 1.1:", timeout=35000)
                time.sleep(1.2)
                page.screenshot(path=str(FIGURES_DIR / "ui_workspace5_longitudinal_4d.png"), full_page=False)
                print("[E2E] Workspace 5 (4D Longitudinal) verified + screenshot saved.")

                # Slide-Over Copilot Drawer
                page.get_by_role("button", name="AI Copilot").click()
                page.wait_for_selector("text=Zero-Hallucination Clinical Copilot", timeout=10000)
                page.get_by_role("button", name="Compare Surgery vs 60Gy Radiotherapy").click()
                page.wait_for_selector("text=called: digital_twin_pde", timeout=25000)
                time.sleep(1.0)
                page.screenshot(path=str(FIGURES_DIR / "ui_copilot_drawer.png"), full_page=False)
                print("[E2E] Zero-Hallucination Copilot Drawer verified + screenshot saved.")

                # Verify STL & Clinical PDF endpoints via live HTTP
                with httpx.Client(trust_env=False, timeout=45.0) as http:
                    r_stl = http.get("http://127.0.0.1:8000/api/studies/1.2.826.0.1.3680043.2027.1001/mesh")
                    assert r_stl.status_code == 200 and r_stl.json()["face_count"] > 100
                    r_stl_dl = http.get(f"http://127.0.0.1:8000{r_stl.json()['stl_url']}")
                    assert r_stl_dl.status_code == 200 and len(r_stl_dl.content) > 1000

                    r_pdf = http.post(
                        "http://127.0.0.1:8000/api/exports/clinical-pdf",
                        json={"study_uid": "1.2.826.0.1.3680043.2027.1001"},
                    )
                    assert r_pdf.status_code == 200
                    r_pdf_dl = http.get(f"http://127.0.0.1:8000{r_pdf.json()['download_url']}")
                    assert r_pdf_dl.status_code == 200 and r_pdf_dl.content[:4] == b"%PDF"
                print("[E2E] Live .STL and Clinical PDF downloads verified (HTTP 200).")

                assert len(page_errors) == 0, f"Unhandled page errors: {page_errors}"
                assert len(console_errors) == 0, f"Console errors detected: {console_errors}"
            except Exception:
                page.screenshot(path=str(FIGURES_DIR / "_debug_failure.png"))
                print("Failed URLs:", failed_urls)
                print("Console errors:", console_errors)
                print("Page errors:", page_errors)
                raise
            finally:
                print("[E2E] Closing browser cleanly...")
                try:
                    page.goto("about:blank", timeout=3000)
                except Exception:
                    pass
                try:
                    context.close()
                except Exception:
                    pass
                try:
                    browser.close()
                except Exception:
                    pass
    finally:
        print("[E2E] Terminating backend/frontend servers...")
        _kill_proc_tree(backend_proc)
        _kill_proc_tree(frontend_proc)
        try:
            b_log_f.close()
        except Exception:
            pass
        try:
            f_log_f.close()
        except Exception:
            pass
        if backend_log_path.exists():
            tail = backend_log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
            print("--- BACKEND LOG TAIL ---\n" + tail)
        for p_log in (backend_log_path, frontend_log_path):
            try:
                p_log.unlink(missing_ok=True)
            except OSError:
                pass

    print("[E2E] ALL 5 WORKSPACES, COPILOT, AND EXPORTS VERIFIED SUCCESSFULLY!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
