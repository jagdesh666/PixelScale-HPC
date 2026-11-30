import os
import shutil
import subprocess
from pathlib import Path

DOCS_DIR = Path("docs").resolve()

def find_browser():
    candidates = [
        shutil.which("msedge"),
        shutil.which("chrome"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for c in candidates:
        if c and os.path.exists(c):
            return c
    return None

def export_with_browser(browser_exe, html_name, pdf_name):
    html_path = (DOCS_DIR / html_name).resolve()
    pdf_path = (DOCS_DIR / pdf_name).resolve()
    file_url = html_path.as_uri()

    cmd = [
        browser_exe,
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        file_url
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if pdf_path.exists():
        kb = pdf_path.stat().st_size / 1024.0
        print(f"[CREATED PDF] {pdf_path} ({kb:.1f} KB)")
        return True
    return False

def export_fallback_matplotlib():
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    pdf_path = DOCS_DIR / "FINAL_PROJECT_REPORT.pdf"
    csv_path = Path("benchmark/reports/benchmark_results.csv")
    charts_dir = Path("benchmark/reports/charts")
    df = pd.read_csv(csv_path)
    strong = df[df["suite"] == "strong_scaling"]

    with PdfPages(pdf_path) as pdf:
        fig, ax = plt.subplots(figsize=(11, 8.5))
        ax.axis("off")
        ax.set_title("PixelScale HPC — Performance Benchmark Report", fontsize=18, fontweight="bold", pad=20)
        cols = ["experiment_label", "mpi_processes", "omp_threads", "mean_ms", "speedup", "efficiency_pct", "throughput_mp_sec"]
        sub = strong[cols].round(2)
        tbl = ax.table(cellText=sub.values, colLabels=sub.columns, loc="center", cellLoc="center")
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9)
        tbl.scale(1.1, 1.6)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        for img_file in sorted(charts_dir.glob("*.png")):
            fig, ax = plt.subplots(figsize=(11, 7))
            ax.imshow(plt.imread(str(img_file)))
            ax.axis("off")
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

    print(f"[CREATED PDF] {pdf_path}")

def main():
    browser = find_browser()
    if browser:
        print(f"[+] Using browser engine: {browser}")
        ok1 = export_with_browser(browser, "PROJECT_PROPOSAL.html", "PROJECT_PROPOSAL.pdf")
        ok2 = export_with_browser(browser, "FINAL_PROJECT_REPORT.html", "FINAL_PROJECT_REPORT.pdf")
        if ok1 and ok2:
            print("\n[SUCCESS] Both PDFs are ready inside E:\\PDC_PROJECT\\PixelScale-HPC\\docs\\")
            os.startfile(str(DOCS_DIR))
            return

    print("[!] Browser PDF export unavailable, using Matplotlib PDF generator...")
    export_fallback_matplotlib()
    os.startfile(str(DOCS_DIR))

if __name__ == "__main__":
    main()