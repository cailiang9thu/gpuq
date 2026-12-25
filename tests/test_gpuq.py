"""gpuq 单测：用 FakeProvider（假 GPU）+ 本地执行，不需要真 GPU。
运行：python3 tests/test_gpuq.py   （可设 GPUQ_TEST_DIR 指定临时目录所在盘，例如共享盘）
"""
import asyncio, importlib, json, os, shutil, subprocess, sys, tempfile, time, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
GB = 1024.0


class Base(unittest.TestCase):
    gpus = [{"index": i, "total": 80 * GB, "used": 0} for i in range(4)]

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="gpuqt-", dir=os.environ.get("GPUQ_TEST_DIR"))
        os.environ["GPUQ_HOME"] = self.dir
        os.environ["GPUQ_USER"] = "tester"
        import gpuq
        self.q = importlib.reload(gpuq)
        self.fake = os.path.join(self.dir, "fake.json")
        self.set_gpus(self.gpus)
        cfg = self.q.load_cfg()
        cfg.update(hosts=[{"name": "fake", "transport": "local", "fake_gpus": self.fake}],
                   samples=1, sample_gap=0, cooldown=0, poll_interval=1, reserve_ttl=120, kill_grace=3)
        self.q.save_cfg(cfg)
        self.cfg = self.q.load_cfg()
        self.c = self.q.db()
        self.logs = []

    def tearDown(self):
        for t in self.c.execute("SELECT * FROM tasks WHERE state='running'").fetchall():
            try:
                os.killpg(t["pid"], 9)
            except Exception:
                pass
        shutil.rmtree(self.dir, ignore_errors=True)

    def set_gpus(self, gpus):
        with open(self.fake, "w") as f:
            json.dump(gpus, f)

    def cli(self, *args, check=True):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "gpuq.py")] + list(args), stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, universal_newlines=True, env=os.environ.copy())
        if check and r.returncode != 0:
            raise AssertionError(r.stdout)
        return r.stdout

    def add(self, *args, cmd="sleep 30"):
        out = self.cli("add", "--no-daemon", *args, "--", cmd)
        return int(out.split("#")[1].split("（")[0])

    def tick(self, **over):
        cfg = dict(self.q.load_cfg(), **over)
        asyncio.run(self.q.Scheduler(cfg, self.c, self.logs.append).tick())

    def task(self, tid):
        return self.c.execute("SELECT * FROM tasks WHERE id=?", (tid,)).fetchone()

    def wait_state(self, tid, states, timeout=15):
        t0 = time.time()
        while time.time() - t0 < timeout:
            self.tick()
            if self.task(tid)["state"] in states:
                return self.task(tid)
            time.sleep(0.5)
        self.fail("#%d 未进入 %s，当前 %s" % (tid, states, self.task(tid)["state"]))


class TestThreshold(Base):
    def test_boundary(self):
        self.set_gpus([{"index": 0, "total": 1000, "used": 299}, {"index": 1, "total": 1000, "used": 300}])
        a = self.add()
        b = self.add()
        self.tick()
        self.assertEqual(self.task(a)["state"], "running")
        self.assertEqual(json.loads(self.task(a)["gpus"]), [0])  # 29.9% 可放
        self.assertEqual(self.task(b)["state"], "queued")       # 30.0% 不可放；GPU0 已被预留占满

    def test_custom_threshold(self):
        self.set_gpus([{"index": 0, "total": 1000, "used": 400}])
        a = self.add()
        self.tick()
        self.assertEqual(self.task(a)["state"], "queued")
        self.tick(mem_threshold=0.5)
        self.assertEqual(self.task(a)["state"], "running")

    def test_mem_requirement(self):
        self.set_gpus([{"index": 0, "total": 80 * GB, "used": 20 * GB}])
        a = self.add("--mem", "70G")
        self.tick()
        self.assertEqual(self.task(a)["state"], "queued")
        self.assertIn("剩余显存不足", self.q.gpu_block_reason(self.cfg, self.q.gpu_view(self.cfg, self.c)[("fake", 0)],
                                                         time.time(), self.task(a)))


class TestAntiThrash(Base):
    def test_one_task_per_gpu_per_tick(self):
        self.set_gpus([{"index": i, "total": 80 * GB, "used": 0} for i in range(2)])
        ids = [self.add() for _ in range(3)]
        self.tick()
        st = [self.task(i) for i in ids]
        running = [t for t in st if t["state"] == "running"]
        self.assertEqual(len(running), 2)
        self.assertEqual(sorted(json.loads(t["gpus"])[0] for t in running), [0, 1])
        self.assertEqual(st[2]["state"], "queued")

    def test_reservation_blocks_stack_until_ttl(self):
        self.set_gpus([{"index": 0, "total": 80 * GB, "used": 0}])
        a, b = self.add(), self.add()  # a 不占显存（假任务），只靠预留挡住 b
        self.tick()
        self.tick()
        self.assertEqual(self.task(b)["state"], "queued")
        self.c.execute("UPDATE reservations SET expires_at=?", (time.time() - 1,))
        self.tick()
        self.assertEqual(self.task(b)["state"], "running")  # 预留过期、占比 0% → 允许叠加
        self.assertEqual(self.task(a)["gpus"], self.task(b)["gpus"])

    def test_reservation_released_on_growth_then_stack(self):
        self.set_gpus([{"index": 0, "total": 80 * GB, "used": 0}])
        a = self.add("--mem", "8G", "-e", "GPUQ_FAKE_MEM_MB=%d" % (8 * GB))
        b = self.add()
        self.tick()
        self.assertEqual(self.task(a)["state"], "running")
        self.tick()  # 观测到显存 +8G ≥ 预留×0.8 → 释放；占比 10% < 30% → b 叠加上去
        self.assertEqual(self.c.execute("SELECT COUNT(*) FROM reservations WHERE task_id=?", (a,)).fetchone()[0], 0)
        self.assertEqual(self.task(b)["state"], "running")
        self.assertEqual(json.loads(self.task(b)["gpus"]), [0])

    def test_no_stack_when_task_fills_threshold(self):
        self.set_gpus([{"index": 0, "total": 80 * GB, "used": 0}])
        a = self.add("--mem", "30G", "-e", "GPUQ_FAKE_MEM_MB=%d" % (30 * GB))
        b = self.add()
        self.tick()
        self.tick()
        self.tick()
        self.assertEqual(self.task(a)["state"], "running")
        self.assertEqual(self.task(b)["state"], "queued")  # 实际占用 37.5% ≥ 30%

    def test_cooldown(self):
        self.set_gpus([{"index": 0, "total": 80 * GB, "used": 0}])
        self.add("--mem", "1G")
        b = self.add("--mem", "1G")
        self.tick(cooldown=60)
        self.tick(cooldown=60)
        self.assertEqual(self.task(b)["state"], "queued")
        self.tick(cooldown=0)
        self.assertEqual(self.task(b)["state"], "running")


class TestConstraints(Base):
    def test_multi_gpu_and_exclusive(self):
        self.set_gpus([{"index": 0, "total": 1000, "used": 100, "nprocs": 1},
                       {"index": 1, "total": 1000, "used": 0}, {"index": 2, "total": 1000, "used": 0}])
        e = self.add("--exclusive")
        m = self.add("-g", "2")
        self.tick()
        self.assertEqual(self.task(e)["state"], "running")
        self.assertIn(json.loads(self.task(e)["gpus"])[0], (1, 2))  # 独占只上空卡
        self.assertEqual(self.task(m)["state"], "running")          # GPU0(10%) + 剩下的空卡，不碰独占卡
        self.assertNotIn(json.loads(self.task(e)["gpus"])[0], json.loads(self.task(m)["gpus"]))
        f = self.add()
        self.c.execute("UPDATE reservations SET expires_at=0")
        self.tick()
        self.assertNotEqual(json.loads(self.task(f)["gpus"] or "[]"), json.loads(self.task(e)["gpus"]))  # 独占卡不叠加

    def test_on_and_priority(self):
        a = self.add("--on", "3")
        lo = self.add("-p", "0")
        hi = self.add("-p", "5")
        self.tick()
        self.assertEqual(json.loads(self.task(a)["gpus"]), [3])
        self.assertEqual(self.task(hi)["state"], "running")
        self.assertEqual(json.loads(self.task(hi)["gpus"]), [0])  # 高优先级先挑最空的卡
        self.assertEqual(self.task(lo)["state"], "running")

    def test_host_users(self):
        me = self.q.login_user()
        cfg = self.q.load_cfg()
        cfg["hosts"][0]["users"] = ["nobody-else"]
        self.q.save_cfg(cfg)
        out = self.cli("add", "--no-daemon", "--host", "fake", "--", "sleep 30", check=False)
        self.assertIn("仅限账户 nobody-else", out)                   # 账户不在名单、指定受限主机：直接拒绝
        cfg["hosts"].append({"name": "open", "transport": "local", "fake_gpus": self.fake})
        self.q.save_cfg(cfg)
        t = self.add()                                              # 只能去 open
        self.tick()
        self.assertEqual(self.task(t)["host"], "open")
        gpus, hl = self.cli("gpus"), self.cli("host", "list")   # 名单外的账户看不到受限主机
        self.assertNotIn("fake ", gpus)
        self.assertIn("open", gpus)
        self.assertNotIn("fake", hl)
        self.assertNotIn("fake", json.dumps(json.loads(self.cli("status", "--json"))["gpus"]))
        cfg["hosts"][0]["users"] = [me]
        self.q.save_cfg(cfg)
        r = self.add("--host", "fake")                              # 名单里的账户可以去，也看得到
        self.tick()
        self.assertEqual(self.task(r)["host"], "fake")
        self.assertIn("仅%s账户" % me, self.cli("gpus"))
        self.assertIn("仅限账户 %s" % me, self.cli("host", "list"))

    def test_non_root_owner_is_login(self):
        me = self.q.login_user()
        if me == "root":
            self.skipTest("需以非 root 运行")
        t = self.add()                                              # GPUQ_USER=tester 被忽略
        self.assertEqual(self.task(t)["owner"], me)
        self.assertEqual(self.task(t)["run_as"], me)
        out = self.cli("add", "--no-daemon", "-u", "root", "--", "true", check=False)
        self.assertIn("不能指定提交人", out)
        os.environ["USER"] = os.environ["LOGNAME"] = "root"        # 改环境变量冒充无效
        try:
            self.assertEqual(self.task(self.add())["run_as"], me)
        finally:
            os.environ["USER"] = os.environ["LOGNAME"] = me

    def test_tampered_task_rejected(self):
        a = self.add(cmd="sleep 30")
        b = self.add(cmd="sleep 30")
        self.c.execute("UPDATE tasks SET cmd='echo pwned' WHERE id=?", (a,))   # 改库换命令
        other = "root" if self.q.login_user() != "root" else "nobody"
        self.c.execute("UPDATE tasks SET run_as=? WHERE id=?", (other, b))     # 改库冒充别的账户
        self.tick()
        self.assertEqual(self.task(a)["state"], "failed")
        self.assertIn("身份校验失败", self.task(a)["error"])
        self.assertEqual(self.task(b)["state"], "failed")
        self.assertIn("身份校验失败", self.task(b)["error"])


class TestLifecycle(Base):
    def test_done_failed_log(self):
        ok = self.add(cmd="echo hello-$CUDA_VISIBLE_DEVICES; exit 0")
        bad = self.add(cmd="exit 3")
        self.wait_state(ok, ("done",))
        t = self.wait_state(bad, ("failed",))
        self.assertEqual(t["exit_code"], 3)
        log = open(os.path.join(self.dir, "tasks", str(ok), "out.log")).read()
        self.assertIn("hello-", log)

    def test_rm_queued_and_kill_running(self):
        self.set_gpus([{"index": 0, "total": 80 * GB, "used": 0}])
        a, b = self.add(cmd="sleep 60"), self.add()
        self.tick()
        self.assertEqual(self.task(a)["state"], "running")
        self.assertIn("已退出排队", self.cli("rm", str(b)))
        self.assertIn("--kill", self.cli("rm", str(a)))
        out = self.cli("rm", str(a), "--kill")
        self.assertIn("已终止", out)
        self.assertEqual(self.task(a)["state"], "killed")
        time.sleep(0.5)
        with self.assertRaises(OSError):
            os.kill(self.task(a)["pid"], 0)
        self.tick()
        self.assertEqual(self.task(b)["state"], "removed")

    def test_kill_escalates_when_child_ignores_term(self):
        """外层 bash 收到 TERM 就退出，但子进程忽略 TERM：必须按整个进程组判断存活，到期补发 KILL。"""
        pidf = os.path.join(self.dir, "child.pid")
        a = self.add(cmd="exec %s -c \"import signal,os,time; signal.signal(15, signal.SIG_IGN); "
                         "open('%s','w').write(str(os.getpid())); time.sleep(60)\"" % (sys.executable, pidf))
        self.tick()
        t0 = time.time()
        while time.time() - t0 < 10 and not (os.path.exists(pidf) and open(pidf).read()):
            time.sleep(0.1)
        child = int(open(pidf).read())
        out = self.cli("rm", str(a), "--kill")
        time.sleep(0.5)
        try:
            with open("/proc/%d/stat" % child) as f:
                state = f.read().rsplit(")", 1)[1].split()[0]
        except OSError:
            state = "gone"
        if state not in ("Z", "X", "gone"):  # 僵尸 = 已死、等 init 回收
            os.kill(child, 9)
            self.fail("子进程还活着（%s）：%s" % (state, out))
        self.assertIn("KILL", out)

    def test_rm_other_users_needs_force(self):
        a = self.add()
        self.c.execute("UPDATE tasks SET owner='someone' WHERE id=?", (a,))
        self.assertIn("--force", self.cli("rm", str(a)))
        self.assertEqual(self.task(a)["state"], "queued")
        self.assertIn("已退出排队", self.cli("rm", str(a), "--force"))

    def test_starting_recovery(self):
        a = self.add()
        self.c.execute("UPDATE tasks SET state='starting',host='fake',gpus='[0]',started_at=? WHERE id=?", (time.time(), a))
        self.tick(cooldown=0)
        # 远端没有该任务目录 → 退回排队 → 同一轮重新调度
        self.assertEqual(self.task(a)["state"], "running")

    def test_lost_when_process_vanishes(self):
        a = self.add(cmd="sleep 60")
        self.tick()
        t = self.task(a)
        os.killpg(t["pid"], 9)
        self.wait_state(a, ("lost",))

    def test_status_renders(self):
        x = self.add(cmd="sleep 60")
        self.add("-g", "8")
        self.tick()
        out = self.cli("status", "-a")
        self.assertIn("运行", out)
        self.assertIn(self.task(x)["owner"], out)
        self.assertIn("← 下一个", out)
        json.loads(self.cli("status", "--json"))


class TestConcurrency(Base):
    def test_parallel_add(self):
        procs = [subprocess.Popen([sys.executable, "-c",
                                   "import subprocess,sys\nfor i in range(15): subprocess.run([sys.executable, %r, 'add', '--no-daemon', '--', 'true'], stdout=subprocess.DEVNULL, check=True)"
                                   % os.path.join(ROOT, "gpuq.py")], env=os.environ.copy()) for _ in range(4)]
        for p in procs:
            self.assertEqual(p.wait(), 0)
        n = self.c.execute("SELECT COUNT(DISTINCT id) FROM tasks").fetchone()[0]
        self.assertEqual(n, 60)

    def test_single_daemon(self):
        p1 = subprocess.Popen([sys.executable, os.path.join(ROOT, "gpuq.py"), "daemon", "run"], env=os.environ.copy(),
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(50):
                if self.q.daemon_info():
                    break
                time.sleep(0.1)
            self.assertIsNotNone(self.q.daemon_info())
            t0 = time.time()
            r = subprocess.run([sys.executable, os.path.join(ROOT, "gpuq.py"), "daemon", "run"], env=os.environ.copy(),
                               stdout=subprocess.PIPE, universal_newlines=True, timeout=30)
            self.assertEqual(r.returncode, 1)
            self.assertIn("已在运行", r.stdout)
            a = self.add(cmd="exit 0")
            for _ in range(40):
                if self.task(a)["state"] == "done":
                    break
                time.sleep(0.5)
            self.assertEqual(self.task(a)["state"], "done")  # 守护进程真实跑通
        finally:
            p1.terminate()
            p1.wait(10)
        self.assertIsNone(self.q.daemon_info())


class TestWait(Base):
    """add --wait / log -f：需要真实守护进程。"""
    def setUp(self):
        super().setUp()
        self.d = subprocess.Popen([sys.executable, os.path.join(ROOT, "gpuq.py"), "daemon", "run"], env=os.environ.copy(),
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(50):
            if self.q.daemon_info():
                break
            time.sleep(0.1)

    def tearDown(self):
        self.d.terminate()
        self.d.wait(10)
        super().tearDown()

    def wait_cli(self, *args):
        return subprocess.Popen([sys.executable, os.path.join(ROOT, "gpuq.py"), "add", "--wait"] + list(args),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                                env=os.environ.copy())

    def last_id(self):
        return self.c.execute("SELECT MAX(id) FROM tasks").fetchone()[0]

    def until(self, fn, timeout=20):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if fn():
                return True
            time.sleep(0.2)
        self.fail("超时")

    def test_wait_streams_and_returns_exit_code(self):
        p = self.wait_cli("--", "echo line1; sleep 1; echo line2; exit 4")
        out, err = p.communicate(timeout=60)
        self.assertEqual(p.returncode, 4)
        self.assertIn("line1", out)
        self.assertIn("line2", out)
        self.assertIn("退出码 4", err)

    def test_ctrl_c_while_queued_leaves_queue(self):
        self.set_gpus([{"index": 0, "total": 1000, "used": 900}])  # 卡满，只能排队
        p = self.wait_cli("--", "echo never")
        self.until(lambda: self.last_id() is not None)
        tid = self.last_id()
        time.sleep(1.5)
        p.send_signal(2)
        out, err = p.communicate(timeout=30)
        self.assertEqual(p.returncode, 130)
        self.assertIn("已退出排队", err)
        self.assertEqual(self.task(tid)["state"], "removed")

    def test_ctrl_c_while_running_kills(self):
        p = self.wait_cli("--", "echo started; sleep 120")
        self.until(lambda: self.last_id() is not None and self.task(self.last_id())["state"] == "running")
        tid = self.last_id()
        pid = self.task(tid)["pid"]
        time.sleep(1)
        p.send_signal(2)
        out, err = p.communicate(timeout=30)
        self.assertEqual(p.returncode, 130)
        self.assertIn("started", out)
        self.assertIn("已终止", err)
        self.assertEqual(self.task(tid)["state"], "killed")
        time.sleep(0.5)
        with self.assertRaises(OSError):
            os.kill(pid, 0)

    def test_sighup_also_cancels(self):
        self.set_gpus([{"index": 0, "total": 1000, "used": 900}])
        p = self.wait_cli("--", "echo never")
        self.until(lambda: self.last_id() is not None)
        time.sleep(1)
        p.send_signal(1)
        p.communicate(timeout=30)
        self.assertEqual(self.task(self.last_id())["state"], "removed")

    def test_log_follow_waits_for_queued_then_exits(self):
        self.set_gpus([{"index": 0, "total": 1000, "used": 900}])
        tid = self.add(cmd="echo from-log; exit 0")
        p = subprocess.Popen([sys.executable, os.path.join(ROOT, "gpuq.py"), "log", "-f", str(tid)],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, env=os.environ.copy())
        time.sleep(2)
        self.assertIsNone(p.poll())  # 还在排队，log -f 等着
        self.set_gpus([{"index": 0, "total": 1000, "used": 0}])
        out, err = p.communicate(timeout=60)
        self.assertEqual(p.returncode, 0)
        self.assertIn("from-log", out)

    def test_log_follow_ctrl_c_does_not_kill(self):
        tid = self.add(cmd="sleep 60")
        self.until(lambda: self.task(tid)["state"] == "running")
        p = subprocess.Popen([sys.executable, os.path.join(ROOT, "gpuq.py"), "log", "-f", str(tid)],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, env=os.environ.copy())
        time.sleep(1.5)
        p.send_signal(2)
        p.communicate(timeout=30)
        self.assertEqual(self.task(tid)["state"], "running")


class TestAsync(Base):
    """asyncio 实现：多机采样并发、同一轮多个启动并发、超时杀子进程、守护进程被 kick 及时唤醒。"""

    def test_probes_run_concurrently(self):
        cfg = self.q.load_cfg()
        cfg["hosts"] = [{"name": "f%d" % i, "transport": "local", "fake_gpus": self.fake} for i in range(4)]
        self.q.save_cfg(cfg)
        t0 = time.time()
        self.tick(samples=3, sample_gap=1.0)  # 每台至少 2s；串行要 8s+
        el = time.time() - t0
        self.assertLess(el, 5.0, "4 台采样耗时 %.1fs，没有并发" % el)
        self.assertEqual(self.c.execute("SELECT COUNT(*) FROM host_state WHERE ok=1").fetchone()[0], 4)

    def test_concurrency_limit(self):
        cfg = self.q.load_cfg()
        cfg["hosts"] = [{"name": "f%d" % i, "transport": "local", "fake_gpus": self.fake} for i in range(4)]
        self.q.save_cfg(cfg)
        t0 = time.time()
        self.tick(samples=2, sample_gap=1.0, max_concurrency=1)  # 限 1 路 → 退化为串行，≥4s
        self.assertGreaterEqual(time.time() - t0, 4.0)

    def test_launches_in_one_tick_are_concurrent_and_distinct(self):
        ids = [self.add(cmd="sleep 30") for _ in range(4)]
        self.tick()
        gpus = sorted(json.loads(self.task(i)["gpus"])[0] for i in ids)
        self.assertEqual(gpus, [0, 1, 2, 3])
        self.assertTrue(all(self.task(i)["state"] == "running" for i in ids))

    def test_agent_timeout_kills_subprocess(self):
        slow = os.path.join(self.dir, "slow_agent.py")
        with open(slow, "w") as f:
            f.write("import os, time\nopen(%r, 'w').write(str(os.getpid()))\ntime.sleep(60)\n"
                    % os.path.join(self.dir, "slow.pid"))
        self.q.AGENT = slow
        h = {"name": "fake", "transport": "local"}
        t0 = time.time()
        with self.assertRaises(RuntimeError) as cm:
            asyncio.run(self.q.agent_call_async(self.cfg, h, "probe", {}, timeout=1))
        self.assertIn("超时", str(cm.exception))
        self.assertLess(time.time() - t0, 5)
        pid = int(open(os.path.join(self.dir, "slow.pid")).read())
        time.sleep(0.2)
        with self.assertRaises(OSError):
            os.kill(pid, 0)

    def test_daemon_wakes_on_kick(self):
        cfg = self.q.load_cfg()
        cfg["poll_interval"] = 30  # 不靠轮询，只靠 kick 唤醒
        self.q.save_cfg(cfg)
        d = subprocess.Popen([sys.executable, os.path.join(ROOT, "gpuq.py"), "daemon", "run"], env=os.environ.copy(),
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(50):
                if self.c.execute("SELECT value FROM meta WHERE key='last_tick'").fetchone():
                    break
                time.sleep(0.2)
            tid = self.add(cmd="exit 0")
            t0 = time.time()
            while time.time() - t0 < 10 and self.task(tid)["state"] == "queued":
                time.sleep(0.2)
            self.assertNotEqual(self.task(tid)["state"], "queued", "入队后 10s 内未被调度（kick 没唤醒）")
        finally:
            d.terminate()
            self.assertEqual(d.wait(10), 0)  # SIGTERM 优雅退出


class TestIdleReclaim(Base):
    """闲置回收：调度前统计利用率滑窗，低利用的占卡任务在有排队需求时回收。"""
    IDLE = dict(idle_reclaim=True, idle_window=60, idle_min_samples=1, idle_max_util=5, idle_peak_util=20,
                idle_grace=0, idle_duration=0, idle_force_after=0, idle_queue_wait=0, idle_min_mem=0.1)

    def setup_idle(self, util=0, mem="40G"):
        self.set_gpus([{"index": 0, "total": 80 * GB, "used": 0, "util": util}])
        self.a = self.add("--exclusive", "-e", "GPUQ_FAKE_MEM_MB=%d" % (40 * GB), "-e", "GPUQ_UTIL_TEST=1", cmd="sleep 60")
        self.tick()
        self.assertEqual(self.task(self.a)["state"], "running")
        self.b = self.add(cmd="sleep 30")  # 排队等着同一张卡

    def test_disabled_by_default(self):
        self.setup_idle()
        self.tick()
        self.tick()
        self.assertEqual(self.task(self.a)["state"], "running")

    def test_reclaims_idle_when_queue_waits(self):
        self.setup_idle()
        self.tick(**self.IDLE)  # 第 1 次统计到 0% → 记 idle_since
        self.tick(**self.IDLE)  # 持续低利用 + 有排队 → 回收
        t = self.task(self.a)
        self.assertEqual(t["state"], "killed")
        self.assertIn("闲置回收", t["note"])
        self.tick(**self.IDLE)  # 下一轮把排队任务放上去
        self.assertEqual(self.task(self.b)["state"], "running")

    def test_busy_gpu_not_reclaimed(self):
        self.setup_idle(util=100)
        self.tick(**self.IDLE)
        self.tick(**self.IDLE)
        self.assertEqual(self.task(self.a)["state"], "running")

    def test_peak_util_resets_idle(self):
        self.setup_idle(util=50)  # 窗口内有一个 50% 的采样 → 计时清零
        self.tick(**dict(self.IDLE, idle_min_samples=2))
        self.assertEqual(self.task(self.a)["idle_since"], None)
        self.set_gpus([{"index": 0, "total": 80 * GB, "used": 0, "util": 0}])
        self.tick(**dict(self.IDLE, idle_min_samples=2))
        self.assertEqual(self.task(self.a)["state"], "running")  # 清零后只低利用 1 次，还不够
        self.tick(**dict(self.IDLE, idle_min_samples=2))
        self.assertEqual(self.task(self.a)["state"], "killed")

    def test_average_util_must_be_low(self):
        # 5% 与 15% 交替（都 ≤ idle_peak_util），平均 10% > idle_max_util → 不回收
        self.set_gpus([{"index": 0, "total": 80 * GB, "used": 0, "util": 0}])
        self.a = self.add("--exclusive", "-e", "GPUQ_FAKE_MEM_MB=%d" % (40 * GB), cmd="sleep 60")
        self.tick()
        self.add()
        for u in (5, 15, 5, 15):
            self.set_gpus([{"index": 0, "total": 80 * GB, "used": 0, "util": u}])
            self.tick(**dict(self.IDLE, idle_min_samples=2))
        self.assertEqual(self.task(self.a)["state"], "running")
        # 之后连续 0% 采样把平均拉回 5% 以下 → 回收
        self.set_gpus([{"index": 0, "total": 80 * GB, "used": 0, "util": 0}])
        for _ in range(4):
            self.tick(**dict(self.IDLE, idle_min_samples=2))
        self.assertEqual(self.task(self.a)["state"], "killed")

    def test_grace_after_start(self):
        self.setup_idle()
        self.tick(**dict(self.IDLE, idle_grace=3600))
        self.tick(**dict(self.IDLE, idle_grace=3600))
        self.assertEqual(self.task(self.a)["state"], "running")

    def test_no_reclaim_without_queue_unless_forced(self):
        self.set_gpus([{"index": 0, "total": 80 * GB, "used": 0, "util": 0}])
        self.a = self.add("--exclusive", "-e", "GPUQ_FAKE_MEM_MB=%d" % (40 * GB), cmd="sleep 60")
        self.tick()
        self.tick(**self.IDLE)
        self.tick(**self.IDLE)
        self.assertEqual(self.task(self.a)["state"], "running")  # 无排队，不强收
        self.tick(**dict(self.IDLE, idle_force_after=0.0001))    # 设了强收时限 → 回收
        self.assertEqual(self.task(self.a)["state"], "killed")

    def test_opt_out_env(self):
        self.set_gpus([{"index": 0, "total": 80 * GB, "used": 0, "util": 0}])
        self.a = self.add("--exclusive", "-e", "GPUQ_FAKE_MEM_MB=%d" % (40 * GB), "-e", "GPUQ_NO_RECLAIM=1", cmd="sleep 60")
        self.tick()
        self.add()
        self.tick(**self.IDLE)
        self.tick(**self.IDLE)
        self.assertEqual(self.task(self.a)["state"], "running")

    def test_exempt_names_config(self):
        self.set_gpus([{"index": 0, "total": 80 * GB, "used": 0, "util": 0}])
        self.a = self.add("-n", "apx-ep-main", "--exclusive", "-e", "GPUQ_FAKE_MEM_MB=%d" % (40 * GB), cmd="sleep 60")
        self.tick()
        self.add()
        self.tick(**dict(self.IDLE, idle_exempt_names=["^apx-ep-"], idle_force_after=0.0001))
        self.tick(**dict(self.IDLE, idle_exempt_names=["^apx-ep-"], idle_force_after=0.0001))
        self.assertEqual(self.task(self.a)["state"], "running")
        self.assertIsNone(self.task(self.a)["idle_since"])  # 豁免任务不计时

    def test_dry_run_does_not_kill(self):
        self.setup_idle()
        self.tick(**dict(self.IDLE, idle_reclaim_dry_run=True))
        self.tick(**dict(self.IDLE, idle_reclaim_dry_run=True))
        self.assertEqual(self.task(self.a)["state"], "running")
        self.assertTrue(any("闲置回收" in m for m in self.logs), self.logs)

    def test_show_and_status_display_note(self):
        self.setup_idle()
        self.tick(**self.IDLE)
        self.tick(**self.IDLE)
        self.assertIn("闲置回收", self.cli("show", str(self.a)))
        self.assertIn("闲置回收", self.cli("status", "-a"))


class TestEta(Base):
    """预估剩余时间：只记录和显示，不影响调度。"""

    def remaining(self, tid, now):
        return self.q.eta_remaining(self.task(tid), now)

    def row(self, tid):
        return next(l for l in self.cli("status", "-a").splitlines() if l.startswith("#%d " % tid))

    def test_parse_duration(self):
        for text, sec in (("45m", 2700), ("3h", 10800), ("1d12h", 129600), ("1.5h", 5400), ("2H30M", 9000), ("90s", 90)):
            self.assertEqual(self.q.parse_duration(text), sec, text)
        for bad in ("", "3", "abc", "h", "0h", "-3h", "3h2d", "3h 5"):
            with self.assertRaises(ValueError, msg=bad):
                self.q.parse_duration(bad)

    def test_format(self):
        for sec, text in ((30, "<1m"), (2700, "45m"), (9600, "2h40m"), (10800, "3h"), (93600, "1d2h"), (-4200, "超时 1h10m")):
            self.assertEqual(self.q.fmt_eta(sec), text)

    def test_queue_time_not_counted(self):
        a = self.add("--eta", "6h")
        now = time.time()
        self.c.execute("UPDATE tasks SET created_at=?,est_at=? WHERE id=?", (now - 36000, now - 36000, a))  # 已排队 10h
        self.assertEqual(self.remaining(a, now), 21600)
        self.assertIn("需 6h", self.row(a))
        self.tick()
        t = self.task(a)
        self.assertEqual(t["state"], "running")
        self.assertAlmostEqual(self.remaining(a, t["started_at"] + 3600), 18000, delta=1)  # 从开始运行起倒计时

    def test_update_running_counts_from_now(self):
        a = self.add("--eta", "1h")
        self.tick()
        now = time.time()
        self.c.execute("UPDATE tasks SET started_at=?,est_at=? WHERE id=?", (now - 7800, now - 7800, a))
        self.assertIn("超时 1h10m", self.row(a))
        self.cli("eta", str(a), "3h")
        self.assertAlmostEqual(self.remaining(a, time.time()), 10800, delta=10)
        self.assertNotIn("超时", self.row(a))
        self.assertIn("预计", self.cli("show", str(a)))
        js = next(t for t in json.loads(self.cli("status", "--json"))["tasks"] if t["id"] == a)
        self.assertAlmostEqual(js["remaining_sec"], 10800, delta=20)

    def test_unset_and_clear(self):
        a, b = self.add(), self.add("--eta", "2h")
        self.assertIsNone(self.remaining(a, time.time()))
        self.cli("eta", str(b), "--clear")
        self.assertIsNone(self.remaining(b, time.time()))
        self.assertNotIn("需 ", self.row(b))

    def test_rejects_bad_input(self):
        a = self.add()
        self.assertIn("时长", self.cli("add", "--no-daemon", "--eta", "3", "--", "true", check=False))
        self.assertEqual(self.c.execute("SELECT COUNT(*) FROM tasks").fetchone()[0], 1)  # 没入队
        for args in ((str(a), "3"), (str(a),), (str(a), "3h", "--clear"), ("999", "3h")):
            r = subprocess.run([sys.executable, os.path.join(ROOT, "gpuq.py"), "eta"] + list(args),
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=os.environ.copy())
            self.assertNotEqual(r.returncode, 0, args)
        self.assertIsNone(self.task(a)["est_sec"])

    def test_other_users_need_force(self):
        a = self.add()
        self.c.execute("UPDATE tasks SET owner='someone' WHERE id=?", (a,))
        self.assertIn("--force", self.cli("eta", str(a), "3h", check=False))
        self.assertIsNone(self.task(a)["est_sec"])
        self.cli("eta", str(a), "3h", "--force")
        self.assertEqual(self.task(a)["est_sec"], 10800)

    def test_finished_task(self):
        a = self.add("--eta", "2h", cmd="exit 0")
        self.wait_state(a, ("done",))
        self.assertIsNone(self.remaining(a, time.time()))
        self.assertIn("已结束", self.cli("eta", str(a), "3h", check=False))

    def test_self_report_from_job(self):
        cmd = "%s %s eta $GPUQ_TASK_ID 45m; sleep 30" % (sys.executable, os.path.join(ROOT, "gpuq.py"))
        a = self.add(cmd=cmd)
        self.tick()
        t0 = time.time()
        while time.time() - t0 < 10 and self.task(a)["est_sec"] is None:
            time.sleep(0.2)
        self.assertEqual(self.task(a)["est_sec"], 2700)

    def test_old_db_migrates(self):
        a = self.add()
        cols = [r[1] for r in self.c.execute("PRAGMA table_info(tasks)") if r[1] not in ("est_sec", "est_at")]
        self.c.execute("CREATE TABLE old AS SELECT %s FROM tasks" % ",".join(cols))
        self.c.execute("DROP TABLE tasks")
        self.c.execute("ALTER TABLE old RENAME TO tasks")
        self.cli("eta", str(a), "3h")
        self.assertEqual(self.task(a)["est_sec"], 10800)


class TestPreempt(Base):
    """超时抢占：超过预估一定宽限、且有排队任务确实能用上这张卡时，先 TERM，到期再 KILL。"""
    gpus = [{"index": 0, "total": 80 * GB, "used": 0, "util": 90}]
    ON = dict(preempt=True, preempt_dry_run=False, preempt_kill_grace=30, preempt_settle=0)
    BIG = ("--exclusive", "-e", "GPUQ_FAKE_MEM_MB=%d" % (40 * GB))

    def over(self, *args, est="1h", ran=2.1, cmd="sleep 60"):
        """起一个任务，并把开始时间拨回 ran 小时前。"""
        a = self.add(*(self.BIG + (("--eta", est) if est else ()) + args), cmd=cmd)
        self.tick()
        self.assertEqual(self.task(a)["state"], "running")
        t0 = time.time() - ran * 3600
        self.c.execute("UPDATE tasks SET started_at=?,est_at=CASE WHEN est_sec IS NULL THEN NULL ELSE ? END WHERE id=?", (t0, t0, a))
        return a

    def waiting(self, *args, hours=1.0):
        b = self.add(*args)
        self.c.execute("UPDATE tasks SET created_at=? WHERE id=?", (time.time() - hours * 3600, b))
        return b

    def ptick(self, **over):
        self.tick(**dict(self.ON, **over))

    def assertKept(self, tid, **over):
        self.ptick(**over)
        self.assertEqual(self.task(tid)["state"], "running")
        self.assertIsNone(self.task(tid)["kill_at"])

    def until(self, fn, timeout=15):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if fn():
                return
            time.sleep(0.1)
        self.fail("超时")

    def test_grace(self):
        for est, grace in ((0.5, 1), (6, 3), (24, 12), (72, 12)):
            self.assertEqual(self.q.preempt_grace(self.cfg, est * 3600), grace * 3600)

    def test_off_by_default(self):
        a = self.over()
        self.waiting()
        self.tick()
        self.tick()
        self.assertIsNone(self.task(a)["kill_at"])

    def test_preempts_then_places_waiter(self):
        a = self.over()
        b = self.waiting()
        self.ptick()
        self.assertIn("超时抢占", self.task(a)["note"])
        self.assertIn("#%d" % b, self.task(a)["note"])
        self.until(lambda: (self.ptick(), self.task(a)["state"] == "killed")[1])
        self.until(lambda: (self.ptick(), self.task(b)["state"] == "running")[1])

    def test_kept_when_no_reason(self):
        a = self.over()
        self.assertKept(a)                          # 没人排队
        b = self.waiting(hours=0.1)
        self.assertKept(a)                          # 等得不够久
        self.c.execute("UPDATE tasks SET created_at=created_at-7200 WHERE id=?", (b,))
        self.assertKept(a, preempt_ratio=3)         # 还在宽限内（1h 的 3 倍）
        self.assertKept(a, idle_exempt_names=["^sleep"])
        self.c.execute("UPDATE tasks SET priority=5 WHERE id=?", (a,))
        self.assertKept(a)                          # 排队任务优先级更低
        self.c.execute("UPDATE tasks SET priority=0,est_sec=NULL,est_at=NULL WHERE id=?", (a,))
        self.assertKept(a)                          # 没填预估

    def test_kept_when_waiter_would_not_fit(self):
        a = self.over()
        self.waiting("--mem", "100G")
        self.waiting("-g", "2")
        self.assertKept(a)

    def test_kept_when_free_gpu_exists(self):
        self.set_gpus([{"index": i, "total": 80 * GB, "used": 0, "util": 90} for i in range(2)])
        a = self.over()
        b = self.waiting()
        self.ptick()
        self.assertIsNone(self.task(a)["kill_at"])
        self.assertEqual(self.task(b)["state"], "running")

    def test_kept_when_gpu_shared(self):
        self.set_gpus([{"index": 0, "total": 80 * GB, "used": 0, "util": 90}])
        a, x = (self.add("--mem", "1G", "--eta", "1h", "-e", "GPUQ_FAKE_MEM_MB=%d" % (16 * GB)) for _ in range(2))
        self.tick()
        self.c.execute("UPDATE reservations SET expires_at=0")
        self.tick()
        self.assertEqual([self.task(i)["state"] for i in (a, x)], ["running"] * 2)
        t0 = time.time() - 36000
        self.c.execute("UPDATE tasks SET started_at=?,est_at=?", (t0, t0))
        self.waiting("--exclusive")
        self.assertKept(a)
        self.assertKept(x)

    def test_one_at_a_time_most_overdue_first(self):
        self.set_gpus([{"index": i, "total": 80 * GB, "used": 0, "util": 90} for i in range(2)])
        a = self.over(ran=3)
        ignore = "exec %s -c 'import signal,time; signal.signal(15, signal.SIG_IGN); time.sleep(60)'" % sys.executable
        b = self.over(ran=9, cmd=ignore)
        time.sleep(1)
        self.waiting()
        self.waiting()
        for _ in range(3):
            self.ptick()
        self.assertIsNotNone(self.task(b)["kill_at"])   # 超时比例最大的先停
        self.assertIsNone(self.task(a)["kill_at"])      # 它还没退干净，不再停第二个
        self.assertEqual(self.task(b)["state"], "running")
        self.c.execute("UPDATE tasks SET kill_at=1 WHERE id=?", (b,))  # 到期 → KILL
        self.until(lambda: (self.ptick(preempt=False), self.task(b)["state"] == "killed")[1])

    def test_time_to_save_checkpoint(self):
        ck, ready = os.path.join(self.dir, "ckpt"), os.path.join(self.dir, "ready")
        code = ("import signal,sys,time\n"
                "def h(*_):\n time.sleep(2); open('%s','w').write('saved'); sys.exit(0)\n"
                "signal.signal(15,h); open('%s','w').close()\nwhile True: time.sleep(0.1)\n" % (ck, ready))
        script = os.path.join(self.dir, "train.py")
        with open(script, "w") as f:
            f.write(code)
        a = self.over(cmd="%s %s" % (sys.executable, script))
        self.until(lambda: os.path.exists(ready))
        b = self.waiting()
        self.ptick()
        self.ptick()
        self.assertEqual(self.task(a)["state"], "running")  # 外层 bash 已退出，但还在存 checkpoint
        self.assertEqual(self.task(b)["state"], "queued")   # 卡没腾出来，不放新任务
        self.assertIn("超时抢占", self.cli("status"))
        self.assertIn("正在终止", self.cli("eta", str(a), "3h", check=False))
        self.until(lambda: (self.ptick(), self.task(a)["state"] == "killed")[1])
        self.assertEqual(open(ck).read(), "saved")

    def test_overdue_and_idle_does_not_wait_for_grace(self):
        a = self.over(ran=1.1)                              # 只超时 6 分钟
        self.waiting()
        now = time.time()
        self.assertKept(a)
        self.set_gpus([{"index": 0, "total": 80 * GB, "used": 0, "util": 0}])
        self.c.execute("UPDATE tasks SET idle_since=?,idle_samples=100,idle_sum=0,idle_peak=0 WHERE id=?", (now - 1800, a))
        self.assertKept(a)                                  # 闲置才半小时
        self.c.execute("UPDATE tasks SET idle_since=? WHERE id=?", (now - 3700, a))
        self.ptick()
        self.assertIsNotNone(self.task(a)["kill_at"])

    def test_dry_run_logs_once(self):
        a = self.over()
        self.waiting()
        for _ in range(3):
            self.assertKept(a, preempt_dry_run=True)
        self.assertEqual(len([m for m in self.logs if "[dry-run] 超时抢占" in m]), 1, self.logs)

    def test_status_marks_preemptible_only_when_live(self):
        self.over()
        self.assertNotIn("可抢占", self.cli("status"))
        cfg = self.q.load_cfg()
        cfg.update(preempt=True, preempt_dry_run=True)
        self.q.save_cfg(cfg)
        self.assertNotIn("可抢占", self.cli("status"))
        cfg["preempt_dry_run"] = False
        self.q.save_cfg(cfg)
        self.assertIn("可抢占", self.cli("status"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
