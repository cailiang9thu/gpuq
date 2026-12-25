# gpuq —— 多人共享的 GPU 排队调度

[English](README.md)

队列放在共享盘上的一个目录（`$GPUQ_HOME`，默认 `<仓库>/data`），由一个守护进程 `gpuqd` 统一调度多台机器。只用 Python 标准库（3.6+）。
**规则：某张卡「有效已用显存占比」< 30% 时，就允许把新任务叠加上去。**

## 安装

```bash
git clone https://github.com/thetahealth/gpuq.git /shared/gpuq
ln -s /shared/gpuq/bin/gpuq /usr/local/bin/gpuq
export GPUQ_HOME=/shared/gpuq/data      # 可选；放在各机器都挂载的共享盘上
gpuq host add local                     # 登记当前机器
```

## 快速上手

```bash
export GPUQ_USER=你的名字          # 仅 root 账户需要：非 root 账户的提交人固定为登录名

cd ~/项目目录
conda activate myenv               # 入队时的环境变量（含 conda 环境）和当前目录会原样带给任务
gpuq add -n sft-7b -- python train.py --lr 1e-5
gpuq add -g 2 --mem 30G -- torchrun --nproc_per_node 2 train.py   # 2 张卡，每卡预计 30G
gpuq add -w -- python eval.py      # 前台等待：排队时显示前面还有几个，排上后实时输出，返回任务退出码
                                   #   Ctrl-C：排队中→退出排队；运行中→整组结束任务（终端断开同理，长任务请放 tmux）
gpuq status                        # GPU 占用 + 队列；-a 含已结束，-m 只看自己，-w 持续刷新，--json
gpuq log 12 -f                     # 跟随日志：排队中会先等着，任务结束自动退出；Ctrl-C 只停止观看
                                   #   （日志在共享盘，哪台机器都能看）
gpuq rm 12                         # 删除排队任务
gpuq rm 12 --kill                  # 终止运行中的任务（整个进程组：TERM，10s 后 KILL）
```

在挂了共享盘的其他机器上：`bin/gpuq` 同样能入队、看状态、看日志（任务由守护进程按调度放到各机器上跑）。

某台机器只接指定登录账户提交的任务：`gpuq host add <名字> --ssh <别名> --users root`（其他账户的任务不会被放上去，`--host` 指定它会直接报错；其他账户在 `gpuq ls` / `gpuq gpus` / `gpuq host list` 里也看不到这台机器的卡）。

## 全部命令

| 命令 | 说明 |
| --- | --- |
| `gpuq add [选项] -- 命令` | 入队。`-w/--wait` 前台等待并返回任务退出码（Ctrl-C 退出排队/结束任务）；`-n` 名称、`-g` 卡数、`--mem 20G` 每卡预计显存、`-p` 优先级（大的先）、`--on 0,3` 限定卡、`--host` 限定机器、`--exclusive` 独占空卡、`--eta 6h` 预计总时长、`--cwd`、`-e K=V`、`--no-env`、`-u` 提交人（仅 root 账户可用） |
| `gpuq status` / `st` | 队列状态 |
| `gpuq rm <id...>` | 删除排队任务；`--kill` 终止运行中的；`--all-queued` 删自己所有排队的；`--force` 允许动别人的 |
| `gpuq log <id> [-f] [-n 100]` | 日志 |
| `gpuq show <id>` | 详情（命令、目录、卡、PID、退出码…） |
| `gpuq prio <id> <p>` | 改排队任务优先级 |
| `gpuq eta <id> <时长>` | 设置预估剩余时间，从现在起算（`45m`、`3h`、`1d12h`）；`--clear` 清除；`--force` 允许改别人的 |
| `gpuq gpus` | 实时采样 GPU |
| `gpuq clean [--before 天数]` | 清理已结束任务的记录和日志 |
| `gpuq host list/add/rm` | 管理参与调度的机器 |
| `gpuq daemon start/stop/status` | 守护进程（`add` 时发现没在跑会自动拉起） |

## 调度规则

- **有效已用** = 3 次采样（间隔 1s）的已用显存最大值 + 本队列刚启动任务的「预留」。别人的进程也算在已用里。
- 有效已用 / 总显存 < `mem_threshold`（默认 0.30）的卡可以放任务；声明了 `--mem` 还要求剩余显存够。
- 防抢卡：只有一个守护进程做决定；每张卡每轮最多放一个任务；任务启动后给卡加预留（`--mem` 或 30%×总显存），直到观察到显存涨上来或 120s 后释放；刚放过任务的卡冷却 30s。
- 排序：优先级高的先，同优先级先到先得；放不下的跳过，看后面的（backfill）；排队超 30 分钟的任务会「卡位」，防止一直被插队。
- 预估剩余时间（选填）：`gpuq add --eta 6h` 填预计总时长，开始运行后倒计时；`gpuq eta <id> 3h` 随时修改；任务里可用 `gpuq eta $GPUQ_TASK_ID 45m` 自己上报。
  在 `status` / `show` 里显示（超过则显示「超时」），不影响排队顺序，也不豁免闲置回收；只有开启超时抢占后，超时才可能被终止。
- 超时抢占（默认关，`preempt`）：超时超过宽限（预估的 50%，最少 1h、最多 12h）的任务可被抢占；已超时且闲置满 1h 的不等宽限。没人等就不动。
  触发条件：有任务排队满 30min、优先级不低于它、现有的卡都放不下、且停掉这一个任务后确实放得下（和别的任务共用的卡不算腾空）。一次只停一个，先停超时比例最大的。
  先发 TERM，留 `preempt_kill_grace`（120s）存 checkpoint，再 KILL；状态 `killed`，备注写原因，不会自动重新排队。没填预估的任务、闲置回收豁免的任务都不会被抢占。
  用 `gpuq eta <id> <时长>` 续时间。先开 `preempt_dry_run` 只在 `daemon.log` 记录。
- 闲置回收（默认关，`idle_reclaim`）：每轮放置前统计运行中任务的 GPU 利用率。平均 ≤ `idle_max_util`（5%）且没有 > `idle_peak_util`（20%）的采样即为闲置，出现尖峰清零重计。
  闲置满 `idle_duration`（6h）且有排队满 `idle_queue_wait`（30min）的任务被这张卡挡住，或闲置满 `idle_force_after`（24h），就终止（TERM，`kill_grace` 后 KILL），状态 `killed`，备注写原因。
  豁免：启动后 `idle_grace`（1h）内、有效占比 < `idle_min_mem`（30%）、任务名匹配 `idle_exempt_names`（常驻服务）、入队时带 `-e GPUQ_NO_RECLAIM=1`。先开 `idle_reclaim_dry_run` 只在 `daemon.log` 记录。

配置在 `$GPUQ_HOME/config.json`（阈值、周期、预留、冷却、`service` 服务命令、`owner_path_patterns` 目录推断提交人等），守护进程每轮重新读取，改完即生效。

## 运维

- 常驻：用 supervisord / systemd 托管 `gpuq daemon run`，并把启停命令写进 `config.json` 的 `service`。
- 守护进程日志：`$GPUQ_HOME/daemon.log`；任务目录：`$GPUQ_HOME/tasks/<id>/`（`run.sh`、`out.log`、`rc`）
- 重启/停掉守护进程不会影响正在跑的任务，恢复后按 PID 继续跟踪。
- 单测（不需要 GPU）：`python3 tests/test_gpuq.py`

设计说明见 [docs/design.md](docs/design.md)。

## 许可证

MIT
