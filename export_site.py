"""Make site/: a look-only copy of the website that any free static host can serve.

    python export_site.py

It holds the finished 3D models but no upload, because rebuilding a video needs this computer.
"""
import json
import shutil
from pathlib import Path
from urllib.parse import quote

from fastapi.testclient import TestClient

from app import app

SITE, LIMIT = Path("site"), 25 * 2**20      # free hosts refuse files over 25 MB
client = TestClient(app)


def save(url):
    """Store one API answer under the same path, so the page finds it without changes."""
    res = client.get("/" + quote(url))
    if res.status_code != 200 or len(res.content) > LIMIT:
        return False
    path = SITE / url
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(res.content)
    return True


shutil.rmtree(SITE, ignore_errors=True)
shutil.copytree("web", SITE)
page = SITE / "index.html"
page.write_text(page.read_text(encoding="utf-8").replace("<body>", '<body class="static">'), encoding="utf-8")

save("api/flights")
for name in [f["name"] for f in json.loads((SITE / "api/flights").read_text())]:
    for url in [f"api/report/{name}", f"api/targets/{name}", f"api/layers/{name}", f"api/thumb/{name}.jpg",
                f"api/points/{name}/photo", f"api/points/{name}/confidence"]:
        assert save(url), f"could not export {url}"
    info = client.get("/" + quote(f"api/available/{name}")).json()
    info["debris"] = info["debris"] and save(f"api/points/{name}/debris")
    info["mesh"] = info["mesh"] and save(f"api/mesh/{name}")
    info["textured"] = info["textured"] and all(
        [save(f"api/textured/{name}/{p.name}") for p in Path("data", name, "colmap/mvs").glob("scene_textured*") if p.suffix != ".mvs"])
    out = SITE / "api/available" / name
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(info))
    print(name, {k: v for k, v in info.items() if isinstance(v, bool)})

size = sum(p.stat().st_size for p in SITE.rglob("*") if p.is_file()) / 2**20
print(f"Ready: {SITE.resolve()} ({size:.0f} MB)")
