"""Static web site: the data (``ornizoo site build``, ornizoo/website.py) and the pages."""

import json
import re
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pytest

from ornizoo import export, leaderboard as lb, website
from ornizoo.challenges import CHALLENGES, results_json, run_challenges
from ornizoo.cli import build_parser
from ornizoo.loader import load_model

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["crow", "hummingbird"]     # folding hand + fanned tail, and a 46 Hz hoverer


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    out = tmp_path_factory.mktemp("site") / "data"
    index = website.build(out, ROOT / "models", only=MODELS, quick=True, jobs=1,
                          results_dir=ROOT / "results", log=lambda *a: None)
    return out, index


def _quick_documents():
    """The library's own results documents for the quick configuration."""
    docs = []
    for name in MODELS:
        entry = load_model(ROOT / "models" / name)
        params = {n: {"duration": d} for n, d in website.QUICK_DURATIONS.items()}
        params["gust"]["seeds"] = (1,)
        docs.append(results_json(entry.spec, name, run_challenges(entry, None, params)))
    return docs


# --- schema -------------------------------------------------------------------------

def test_index_schema(site):
    out, index = site
    assert json.loads((out / "index.json").read_text(encoding="utf-8")) == index
    assert index["format"] == website.SITE_FORMAT and index["quick"] is True
    assert list(index["challenges"]) == list(CHALLENGES)
    assert sorted(index["models"]) == MODELS
    for name, info in index["challenges"].items():
        assert info["title"] and info["question"] and info["rules"] and info["measures"]
        rows = index["leaderboard"][name]
        assert sorted(r["model"] for r in rows) == MODELS
        for model in MODELS:
            files = index["replays"][name][model]
            assert len(files) == (len(index["gust_seeds"]) if name == "gust" else 1)
            for f in files:
                assert (out / f["file"]).is_file()
    for model, info in index["models"].items():
        assert (out / info["geometry"]).is_file()
        assert info["fairness"]["power_limit_W"]["value"] == pytest.approx(info["mass_g"] / 10)


def test_replay_files_schema(site):
    out, index = site
    for name in CHALLENGES:
        for model in MODELS:
            for f in index["replays"][name][model]:
                h, a = website.read_container(out / f["file"])
                geo, _ = website.read_container(out / index["models"][model]["geometry"])
                n, P = h["pose_count"], len(h["parts"]) - 1
                assert h["kind"] == "replay" and h["challenge"] == name and h["model"] == model
                assert h["parts"] == geo["parts"]
                assert a["body_pos"].shape == (n, 3) and a["body_pos"].dtype == np.float32
                assert a["body_quat"].shape == (n, 4) and a["part_quat"].shape == (n, P, 4)
                if h["moving_pos"]:
                    assert a["part_pos"].shape == (n, len(h["moving_pos"]), 3)
                assert len(h["static_pos"]) == P
                assert all((s is None) == (k in h["moving_pos"]) for k, s in enumerate(h["static_pos"]))
                assert a["telemetry"].shape == (h["telemetry_count"], len(h["telemetry_columns"]))
                assert np.all(np.isfinite(a["body_pos"]))
                if name == "agility":
                    assert h["scene"]["gates"] and h["scene"]["gate_radius"] > 0
                if name in ("gust", "featherweight"):
                    assert h["scene"]["pace"]["fail_radius"] > 0
                if name == "soaring":
                    assert h["scene"]["ribbon"]["width"] == 8.0 and "battery" in h["telemetry_columns"]


def test_geometry_matches_export(site):
    """The web meshes are the engine's visual model, as the Blender export reads it."""
    out, index = site
    from ornizoo.sim import Simulation
    sim = Simulation(load_model(ROOT / "models" / "crow").spec)
    parts = ["fuselage"] + [f"wing{i}" for i in range(sim.kin.n_wings)] + export.moving_part_names(sim)
    ref, _ = export.visual_geometry(sim.model, parts)
    h, a = website.read_container(out / index["models"]["crow"]["geometry"])
    assert h["parts"] == parts and len(h["meshes"]) == len(ref)
    for k, (m, r) in enumerate(zip(h["meshes"], ref)):
        assert m["part"] == r["body"] and m["rgba"] == r["rgba"]
        pos, idx = a[f"m{k}_pos"], a[f"m{k}_idx"]
        assert idx.max() < len(pos)
        # Same triangles (each corner's position), possibly with vertices split at seams.
        assert np.allclose(np.sort(pos[idx].reshape(-1, 3), axis=0),
                           np.sort(r["verts"][r["faces"]].reshape(-1, 3), axis=0), atol=1e-6)
    assert {m["part"] for m in h["meshes"]} == set(range(len(parts)))


# --- numbers --------------------------------------------------------------------------

def test_leaderboard_equals_library(site):
    _, index = site
    docs = _quick_documents()
    for name in CHALLENGES:
        ranked, others = lb._rows(docs, name)
        rows = index["leaderboard"][name]
        assert [r["model"] for r in rows] == [r["model"] for r in ranked + others]
        for mine, theirs in zip(rows, ranked + others):
            assert mine["score"] == pytest.approx(theirs["score"], abs=1e-9)
            assert mine["score_text"] == lb._fmt(theirs["score"])
            assert mine["note"] == lb._note(name, theirs)
            assert mine["rank"] == (ranked.index(theirs) + 1 if theirs in ranked else None)


def test_replay_ends_on_the_score(site):
    """The running score at the last telemetry sample is the challenge's score."""
    out, index = site
    for model in MODELS:
        for name in ("soaring", "agility", "efficiency"):
            h, a = website.read_container(out / index["replays"][name][model][0]["file"])
            row = next(r for r in index["leaderboard"][name] if r["model"] == model)
            score = a["telemetry"][-1, h["telemetry_columns"].index("score")]
            if name != "efficiency" or row["details"]["reason"] == "ok":
                assert score == pytest.approx(row["score"], abs=1e-3)
            assert h["t_end"] == pytest.approx(row["details"]["t_end"], abs=1e-3)
        h, a = website.read_container(out / index["replays"]["gust"][model][0]["file"])
        row = next(r for r in index["leaderboard"]["gust"] if r["model"] == model)
        seed = row["details"]["per_seed"][0]
        assert h["seed"] == seed["seed"] and h["t_end"] == pytest.approx(seed["t_end"], abs=1e-3)
        assert a["telemetry"][-1, h["telemetry_columns"].index("intensity")] == pytest.approx(
            seed["score"], abs=1e-3)


def test_time_base(site):
    out, index = site
    for model in MODELS:
        spec = load_model(ROOT / "models" / model).spec
        for name in CHALLENGES:
            h, a = website.read_container(out / index["replays"][name][model][0]["file"])
            assert h["pose_rate"] == website.pose_rate(spec)
            assert h["pose_rate"] >= website.SAMPLES_PER_BEAT * spec.limits.f_max
            assert h["pose_count"] == len(website.sample_times(h["t_end"], h["pose_rate"]))
            t = a["telemetry"][:, 0]
            assert t[0] == 0.0 and t[-1] == pytest.approx(h["t_end"], abs=1e-5)
            assert np.all(np.diff(t) > 0) and np.diff(t)[:-1].max() == pytest.approx(
                1 / website.TELEMETRY_HZ, abs=1e-5)
            assert h["telemetry_count"] == len(website.sample_times(h["t_end"], website.TELEMETRY_HZ))


def _world_poses(h, a):
    """Decode a replay file to world poses of every part (as the page does)."""
    qb = a["body_quat"] / 32767.0
    qb /= np.linalg.norm(qb, axis=1, keepdims=True)
    pb = a["body_pos"].astype(float)
    ql = a["part_quat"] / 32767.0
    ql /= np.linalg.norm(ql, axis=-1, keepdims=True)
    n, P = ql.shape[:2]
    local = np.zeros((n, P, 3))
    for k, s in enumerate(h["static_pos"]):
        if s is not None:
            local[:, k] = s
    for m, k in enumerate(h["moving_pos"]):
        local[:, k] = a["part_pos"][:, m] * h["scales"]["part_pos"]
    Rb = website._qmat(qb)
    pos = pb[:, None, :] + np.einsum("kij,kpj->kpi", Rb, local)
    quat = website._qmul(qb[:, None, :], ql)
    return pb, qb, pos, quat


def _same_rotation(q, r, tol):
    return np.minimum(np.abs(q - r).max(-1), np.abs(q + r).max(-1)).max() < tol


def test_poses_round_trip(site):
    """Decoded poses equal the engine's (export.resample and the mocap bodies
    set by Simulation.update_visuals) within the quantisation tolerance."""
    out, index = site
    entry = load_model(ROOT / "models" / "crow")
    h, a = website.read_container(out / index["replays"]["agility"]["crow"][0]["file"])
    rec = export.record(entry, "agility", h["duration"])
    times = website.sample_times(h["t_end"], h["pose_rate"])
    ref = export.resample(rec, h["pose_rate"], 1, export.moving_part_names(rec["sim"]), time=times)
    pb, qb, pos, quat = _world_poses(h, a)
    assert np.abs(pb - ref["body_pos"]).max() < 1e-5
    assert _same_rotation(qb, ref["body_quat"], 1e-4)
    assert np.abs(pos - ref["part_pos"][:, 1:]).max() < 1e-4
    for k in range(pos.shape[1]):
        assert _same_rotation(quat[:, k], ref["part_quat"][:, k + 1], 2e-4), h["parts"][k + 1]
    # At a sample that is a control step, against the engine's own mocap poses.
    t = 0.5
    i = int(np.argmin(np.abs(times - t)))
    assert abs(times[i] - t) < 1e-9
    rec = export.record(entry, "agility", t)
    sim = rec["sim"]
    assert abs(sim.t - t) < 1e-9
    sim.update_visuals()
    for k, name in enumerate(h["parts"][1:]):
        mid = sim.model.body(name).mocapid[0]
        assert np.allclose(pos[i, k], sim.data.mocap_pos[mid], atol=1e-4), name
        assert _same_rotation(quat[i, k], np.asarray(sim.data.mocap_quat[mid]), 2e-4), name


def test_container_round_trip(tmp_path):
    arrays = {"a": np.arange(5, dtype=np.int16), "b": np.ones((2, 3), np.float32),
              "c": np.array([1, 2, 3], np.uint8)}
    website.write_container(tmp_path / "x.bin", {"hello": "world"}, arrays)
    h, a = website.read_container(tmp_path / "x.bin")
    assert h["hello"] == "world"
    for k, v in arrays.items():
        assert np.array_equal(a[k], v) and a[k].dtype == v.dtype
    data = (tmp_path / "x.bin").read_bytes()
    start = 8 + int.from_bytes(data[4:8], "little")
    assert start % 8 == 0 and all(m["offset"] % 8 == 0 for m in h["arrays"].values())


def test_cli_has_site_commands():
    args = build_parser().parse_args(["site", "build", "--quick", "--only", "crow"])
    assert args.quick and args.only == ["crow"] and args.func is website.cmd_site_build
    args = build_parser().parse_args(["site", "serve", "--port", "8123"])
    assert args.port == 8123 and args.func is website.cmd_site_serve


# --- the committed site data ------------------------------------------------------------

COMMITTED = ROOT / "site" / "data" / "index.json"


@pytest.mark.skipif(not COMMITTED.is_file(), reason="site/data not built")
def test_committed_site_matches_results():
    """site/data shows the leaderboard ``ornizoo leaderboard`` builds from
    results/*.json: same ranking, scores equal within platform tolerance."""
    index = json.loads(COMMITTED.read_text(encoding="utf-8"))
    assert index["quick"] is False
    docs = [lb.read_json(ROOT / "results" / f"{f.name}.json")
            for f in lb.model_folders(ROOT / "models")]
    docs = [d for d in docs if d is not None]
    assert sorted(index["models"]) == sorted(d["model"] for d in docs)
    for name in CHALLENGES:
        ranked, others = lb._rows(docs, name)
        rows = index["leaderboard"][name]
        assert [r["model"] for r in rows] == [r["model"] for r in ranked + others]
        for mine, theirs in zip(rows, ranked + others):
            # results/*.json is written by CI on Linux; site/data may have been
            # built on another platform, where the flights differ in the last
            # digits (0.2 % seen on the hovering models). Same ranking, same
            # score within that platform tolerance.
            assert mine["score"] == pytest.approx(theirs["score"], rel=5e-3, abs=1e-9)
    for name, by_model in index["replays"].items():
        for model, files in by_model.items():
            for f in files:
                assert (COMMITTED.parent / f["file"]).is_file(), f["file"]


# --- the static pages: home page (index.html) and leaderboard app (leaderboard.html) ---

SITE = ROOT / "site"
PAGES = ["index.html", "leaderboard.html"]
URL_ATTRS = {"src", "href", "poster"}


class _Refs(HTMLParser):
    """Every URL an HTML page references, plus the elements carrying data-* hooks."""

    def __init__(self):
        super().__init__()
        self.urls, self.elements = [], []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        self.elements.append((tag, a))
        for k, v in a.items():
            if k in URL_ATTRS and v:
                self.urls.append(v)
            elif k == "srcset" and v:
                self.urls += [part.split()[0] for part in v.split(",") if part.strip()]


def _parse(page):
    p = _Refs()
    p.feed((SITE / page).read_text(encoding="utf-8"))
    return p


def _local(url):
    return not re.match(r"^([a-z][a-z0-9+.-]*:|//|#)", url, re.I)


def test_site_pages_exist():
    for f in PAGES + ["css/style.css", "css/nav.css", "css/home.css",
                      "js/app.js", "js/viewer.js", "js/data.js", "js/home.js"]:
        assert (SITE / f).is_file(), f


@pytest.mark.parametrize("page", PAGES)
def test_local_references_resolve(page):
    """Every local src / href / poster / srcset resolves, and is relative (the
    site is published under a sub-path on GitHub Pages)."""
    urls = [u for u in _parse(page).urls if _local(u)]
    assert urls
    for url in urls:
        assert not url.startswith("/"), f"{page}: absolute URL {url}"
        path = url.split("#")[0].split("?")[0]
        assert (SITE / path).is_file(), f"{page}: {url} does not resolve"


def _nav(page):
    html = (SITE / page).read_text(encoding="utf-8")
    m = re.search(r'<nav class="site-nav__links".*?</nav>', html, re.S)
    assert m, page
    return re.sub(r'\s+aria-current="page"', "", m.group(0))


def test_pages_share_the_navigation():
    assert _nav("index.html") == _nav("leaderboard.html")
    home = [u for u in _parse("index.html").urls]
    assert any(u.startswith("leaderboard.html") for u in home)
    assert "index.html" in _parse("leaderboard.html").urls
    assert "https://github.com/SelimSBE/ornithopter-zoo" in home


def test_homepage_links_every_challenge():
    """Each challenge row deep-links into the leaderboard app (#/leaderboard/<name>)."""
    urls = _parse("index.html").urls
    for name in CHALLENGES:
        assert f"leaderboard.html#/leaderboard/{name}" in urls, name


def test_homepage_media_and_text_without_js():
    """Videos are muted, inline and looped, with a poster; images have alt text."""
    els = _parse("index.html").elements
    videos = [a for t, a in els if t == "video"]
    assert len(videos) == 5
    for a in videos:
        assert {"muted", "loop", "playsinline"} <= set(a) and a.get("poster")
        assert "autoplay" not in a          # home.js plays a clip only when it is on screen
    for t, a in els:
        if t == "img":
            assert a.get("alt", "").strip(), a.get("src")


def _text(html_fragment):
    return re.sub(r"<[^>]+>", "", html_fragment).replace("&nbsp;", " ").strip()


@pytest.mark.skipif(not COMMITTED.is_file(), reason="site/data not built")
def test_homepage_numbers_match_site_data():
    """The numbers written into index.html (shown without JavaScript, refreshed
    by home.js) are the ones in site/data/index.json."""
    index = json.loads(COMMITTED.read_text(encoding="utf-8"))
    html = (SITE / "index.html").read_text(encoding="utf-8")
    fields = re.findall(r'data-model="(\w+)" data-field="(\w+)">([^<]*)<', html)
    assert len(fields) >= 14
    for model, field, shown in fields:
        assert float(shown) == pytest.approx(index["models"][model][field]), (model, field)
    ordinal = {1: "1st", 2: "2nd", 3: "3rd"}
    for model in index["models"]:
        box = re.search(rf'data-standings="{model}">(.*?)</ol>', html, re.S)
        assert box, model
        for name, rank, score in re.findall(
                r'data-challenge="(\w+)".*?class="st-r">([^<]*)<.*?class="st-s">([^<]*)<', box.group(1), re.S):
            row = next(r for r in index["leaderboard"][name] if r["model"] == model)
            assert rank == ordinal.get(row["rank"], f"{row['rank']}th"), (model, name)
            assert score.split()[0] == row["score_text"], (model, name)
    for name in CHALLENGES:
        row = re.search(rf'data-trial="{name}">(.*?)</li>', html, re.S).group(1)
        lead = next(r for r in index["leaderboard"][name] if r["rank"] == 1)
        assert _text(re.search(r'trial__lead-model">(.*?)</span>', row).group(1)) == lead["model"]
        assert _text(re.search(r'trial__lead-score">(.*?)</span>', row).group(1)).split()[0] == lead["score_text"]
        assert _text(re.search(r'trial__m">(.*?)</span>', row).group(1)) == index["challenges"][name]["measures"]


def test_media_budget():
    media = SITE / "media"
    files = [f for f in media.iterdir() if f.is_file()]
    total = sum(f.stat().st_size for f in files)
    assert total < 12 * 2**20, f"site/media is {total / 2**20:.1f} MB"
    for f in files:
        assert f.suffix in {".mp4", ".jpg", ".webp"}, f.name
        limit = 2 * 2**20 if f.suffix == ".mp4" else 400 * 2**10
        assert f.stat().st_size < limit, f.name
    # nothing unused is shipped
    used = {u.split("/")[-1] for u in _parse("index.html").urls if u.startswith("media/")}
    assert {f.name for f in files} == used


def test_no_email_addresses_in_site():
    for f in list(SITE.glob("*.html")) + list(SITE.glob("js/*.js")) + list(SITE.glob("css/*.css")):
        assert not re.search(r"[\w.+-]+@[A-Za-z][\w-]*\.[A-Za-z]{2,}", f.read_text(encoding="utf-8")), f.name
