"""Downloads, unpacking and what the page is told about them. No network needed."""

import hashlib
import io
import tarfile
import tempfile
import threading
import zipfile
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, MagicMock, patch

import launch
import voice_jobs
import voice_setup as vs
from voice_setup import Failed, Progress, Stopped

DATA = bytes(range(256)) * 4000
SHA = hashlib.sha256(DATA).hexdigest()


class Resuming(SimpleHTTPRequestHandler):
    """Serves DATA and understands "Range", like the real servers."""

    asked = []

    def log_message(self, *_):
        pass

    def do_GET(self):
        start = self.headers.get("Range")
        Resuming.asked.append(start)
        if self.path.endswith("missing"):
            return self.send_error(404)
        at = int(start.split("=")[1].rstrip("-")) if start else 0
        if at >= len(DATA):
            return self.send_error(416)
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(DATA) - at))
        self.end_headers()
        self.wfile.write(DATA[at:])


class Folder(TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.at = Path(folder.name)


class Downloads(Folder):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Resuming))
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}/"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        super().setUp()
        Resuming.asked.clear()

    def test_a_broken_download_goes_on_where_it_stopped(self):
        (self.at / "x.bin.part").write_bytes(DATA[:5000])
        progress = Progress()
        vs.fetch(self.url + "x.bin", self.at / "x.bin", SHA, progress)
        self.assertEqual((self.at / "x.bin").read_bytes(), DATA)
        self.assertEqual(Resuming.asked, ["bytes=5000-"])
        self.assertEqual((progress.done, progress.total), (len(DATA), len(DATA)))

    def test_a_complete_part_and_a_present_file_are_used(self):
        (self.at / "x.bin.part").write_bytes(DATA)
        vs.fetch(self.url + "x.bin", self.at / "x.bin", SHA, Progress())
        vs.fetch(self.url + "x.bin", self.at / "x.bin", SHA, Progress())
        self.assertEqual(len(Resuming.asked), 1)

    def test_a_damaged_part_is_loaded_again(self):
        (self.at / "x.bin.part").write_bytes(b"?" * 5000)
        vs.fetch(self.url + "x.bin", self.at / "x.bin", SHA, Progress())
        self.assertEqual((self.at / "x.bin").read_bytes(), DATA)
        self.assertEqual(Resuming.asked, ["bytes=5000-", None])

    def test_a_wrong_file_is_never_kept(self):
        with self.assertRaisesRegex(Failed, "校验"):
            vs.fetch(self.url + "x", self.at / "x", "0" * 64, Progress(), tries=2)
        self.assertEqual(list(self.at.iterdir()), [])

    def test_a_missing_file_is_reported_at_once(self):
        with self.assertRaisesRegex(Failed, "404"):
            vs.fetch(self.url + "missing", self.at / "x", SHA, Progress())
        self.assertEqual(len(Resuming.asked), 1)

    def test_the_user_can_stop_it(self):
        progress = Progress()
        progress.stop.set()
        with self.assertRaises(Stopped):
            vs.fetch(self.url + "x", self.at / "x", SHA, progress)
        self.assertFalse((self.at / "x").exists())


class Archives(Folder):
    def tar(self, *members):
        path = self.at / "a.tar"
        with tarfile.open(path, "w") as t:
            for name, link in members:
                info = tarfile.TarInfo(name)
                if link:
                    info.type, info.linkname = tarfile.SYMTYPE, link
                    t.addfile(info)
                else:
                    info.size = 2
                    t.addfile(info, io.BytesIO(b"ok"))
        return path

    def test_unpacking_replaces_the_folder_only_when_complete(self):
        target = self.at / "tool"
        target.mkdir()
        (target / "old").touch()
        vs.unpack(self.tar(("bin/run", None)), target, Progress())
        self.assertEqual((target / "bin" / "run").read_bytes(), b"ok")
        self.assertFalse((target / "old").exists())
        self.assertEqual([p.name for p in self.at.iterdir()], ["tool"])

    def test_nothing_is_written_outside_the_folder(self):
        for member in (("../evil", None), ("a/../../evil", None), ("x", "../../etc")):
            with self.subTest(member), self.assertRaises(Failed):
                vs.unpack(self.tar(member), self.at / "tool", Progress())
            self.assertFalse((self.at / "tool").exists())
            self.assertFalse((self.at / "evil").exists())
        path = self.at / "a.zip"
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("../evil", "x")
        with self.assertRaises(Failed):
            vs.unpack(path, self.at / "tool", Progress())

    def test_a_full_disk_is_noticed_first(self):
        with patch.object(vs.shutil, "disk_usage", return_value=MagicMock(free=10**9)):
            vs.room(5 * 10**8)
            with self.assertRaisesRegex(Failed, "磁盘空间不足"):
                vs.room(10**9)


class Pull:
    """What Ollama answers to a pull."""

    def __init__(self, *lines):
        self.lines = lines

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        pass

    async def aiter_lines(self):
        for line in self.lines:
            yield line


class Jobs(IsolatedAsyncioTestCase):
    def setUp(self):
        self.runtime = MagicMock()
        self.runtime.installed = AsyncMock(return_value={})
        self.runtime.answering = AsyncMock(return_value=True)
        self.runtime.survey = AsyncMock()
        self.runtime.switch = AsyncMock()
        self.runtime.stands_in = False
        self.jobs = voice_jobs.Jobs(self.runtime)
        for name, value in (("graphics", None), ("ollama", "ollama")):
            patched = patch.object(voice_jobs, name, return_value=value)
            patched.start()
            self.addCleanup(patched.stop)
        store = patch.object(voice_jobs.store, "save", return_value={"model"})
        self.save = store.start()
        self.addCleanup(store.stop)

    def answers(self, *lines):
        self.runtime.http.return_value.stream.return_value = Pull(*lines)

    async def finished(self, key):
        await self.jobs.jobs[key].task
        return (await self.jobs.view())["jobs"][key]

    async def test_a_model_is_loaded_counted_and_used(self):
        self.answers(
            '{"status":"pulling","digest":"a","total":100,"completed":40}',
            '{"status":"pulling","digest":"b","total":50,"completed":50}',
            '{"status":"pulling","digest":"a","total":100,"completed":100}',
        )
        found = {"tiny:1b": {"size": 150, "embedding": False}}
        self.jobs.start("model:tiny:1b")
        self.runtime.installed.side_effect = [{}, found, found]
        job = await self.finished("model:tiny:1b")
        self.assertEqual(job["state"], "done", job)
        self.save.assert_called_once_with({"model": "tiny:1b"})
        self.runtime.switch.assert_awaited_once()

    async def test_a_working_choice_is_not_changed(self):
        self.answers()
        self.runtime.stands_in = True
        found = {"tiny:1b": {"size": 1, "embedding": False}}
        self.runtime.installed.side_effect = [{}, found, found]
        self.jobs.start("model:tiny:1b")
        self.assertEqual((await self.finished("model:tiny:1b"))["state"], "done")
        self.save.assert_not_called()

    async def test_errors_are_explained(self):
        self.answers('{"error":"pull model manifest: file does not exist"}')
        self.jobs.start("model:nobody")
        job = await self.finished("model:nobody")
        self.assertEqual(job["state"], "failed")
        self.assertIn("没有 nobody", job["error"])

    async def test_a_download_can_be_stopped_and_started_again(self):
        self.answers('{"status":"pulling manifest"}')
        self.jobs.start("model:tiny")
        self.jobs.stop("model:tiny")
        self.assertEqual((await self.finished("model:tiny"))["state"], "stopped")
        self.jobs.start("model:tiny")
        self.assertEqual((await self.finished("model:tiny"))["state"], "done")

    async def test_only_known_parts_and_plain_names_are_accepted(self):
        for key in ("part:../x", "part:", "model:", "model:-x", "model:a b", "x", ""):
            with self.subTest(key), self.assertRaises(ValueError):
                self.jobs.start(key)
        with self.assertRaises(ValueError):
            self.jobs.start("start", "--help")

    async def test_the_suggestion_fits_the_graphics_card(self):
        for memory, name in ((12288, "qwen2.5:7b"), (6144, "qwen3:4b"), (4096, None)):
            with patch.object(voice_jobs, "graphics", return_value=("card", memory)):
                self.assertEqual(voice_jobs.suggested(), name)
        self.assertIsNone(voice_jobs.suggested())
        view = await self.jobs.view()
        useless = {part["id"] for part in view["parts"] if part["useless"]}
        self.assertEqual(useless, {"voices", "design"})


class Launch(Folder):
    def test_local_settings_are_read(self):
        text = "# note\nexport STREAM_PORT=18700  # mine\nSTREAM_LLM='x y'\nif [ 1 ]\n"
        (self.at / "local.env").write_text(text, "utf-8")
        with (
            patch.object(launch, "HERE", self.at),
            patch.dict("os.environ", {}, clear=True),
        ):
            env = launch.environment()
        self.assertEqual((env["STREAM_PORT"], env["STREAM_LLM"]), ("18700", "x y"))

    def test_a_service_that_does_not_run(self):
        with patch.object(launch, "HERE", self.at):
            self.assertIsNone(launch.ask("/api/status", {}))
            self.assertEqual(launch.stop({}), 0)
