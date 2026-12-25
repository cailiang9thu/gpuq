# gpuq — a shared GPU queue for small teams

[中文说明](README.zh-CN.md)

gpuq is a GPU job queue for a few machines that several people share.
One daemon (`gpuqd`) schedules all jobs. The queue lives in a directory on a shared disk.
gpuq uses only the Python standard library (Python 3.6+). It needs no extra services.

**Rule:** a job can go on a GPU when the GPU's *effective used memory* is below 30% of its total memory.
So several small jobs can share one GPU.

## Install

```bash
git clone https://github.com/thetahealth/gpuq.git /shared/gpuq
ln -s /shared/gpuq/bin/gpuq /usr/local/bin/gpuq
export GPUQ_HOME=/shared/gpuq/data      # optional; the default is <repo>/data
gpuq host add local                     # register the current machine
```

Put `GPUQ_HOME` on a disk that all machines mount (NFS, GPFS, …).
gpuq creates the directory with mode 777 so that all users can submit jobs.

## Quick start

```bash
export GPUQ_USER=alice             # only for the root account; other accounts always use their login name

cd ~/project
conda activate myenv               # the job gets the current environment variables and directory
gpuq add -n sft-7b -- python train.py --lr 1e-5
gpuq add -g 2 --mem 30G -- torchrun --nproc_per_node 2 train.py   # 2 GPUs, about 30 GB each
gpuq add -w -- python eval.py      # wait in the foreground and return the job's exit code
                                   #   Ctrl-C: while queued → leave the queue; while running → stop the job
gpuq status                        # GPUs and queue; -a shows finished jobs, -m shows only yours, -w refreshes
gpuq log 12 -f                     # follow the log; the command stops when the job ends
gpuq rm 12                         # remove a queued job
gpuq rm 12 --kill                  # stop a running job (TERM to the process group, KILL after 10 s)
```

Any machine that mounts the shared disk can run `gpuq add`, `status` and `log`.
The daemon decides where each job runs.

## Commands

| Command | Description |
| --- | --- |
| `gpuq add [options] -- cmd` | Add a job. `-w` wait; `-n` name; `-g` GPU count; `--mem 20G` memory per GPU; `-p` priority (higher first); `--on 0,3` allowed GPUs; `--host` allowed machines; `--exclusive` empty GPUs only; `--eta 6h` expected run time; `--cwd`; `-e K=V`; `--no-env`; `-u` owner (root only) |
| `gpuq status` / `st` | Queue and GPU status |
| `gpuq rm <id...>` | Remove queued jobs. `--kill` stops running jobs; `--all-queued` removes all your queued jobs; `--force` acts on other users' jobs |
| `gpuq log <id> [-f] [-n 100]` | Show the job log |
| `gpuq show <id>` | Job details (command, directory, GPUs, PID, exit code) |
| `gpuq prio <id> <p>` | Change the priority of a queued job |
| `gpuq eta <id> <time>` | Set the estimated remaining time, counted from now (`45m`, `3h`, `1d12h`); `--clear` removes it; `--force` acts on other users' jobs |
| `gpuq gpus` | Sample the GPUs now |
| `gpuq clean [--before days]` | Delete records and logs of finished jobs |
| `gpuq host list/add/rm` | Manage machines. `--ssh <alias>` for remote machines; `--gpus 0,1` limits the GPUs; `--users root` accepts jobs only from these accounts |
| `gpuq daemon start/stop/status` | Manage the daemon. `gpuq add` starts it when it is not running |

## Scheduling

- **Effective used memory** = the maximum used memory over 3 samples (1 s apart) + the reservations of jobs that gpuq started recently. Processes from outside the queue also count.
- A GPU accepts a job when effective used / total < `mem_threshold` (default 0.30). With `--mem`, the free memory must also be at least that amount.
- Only the daemon places jobs. It places at most one job per GPU per round.
  After a start, it reserves memory on the GPU (`--mem`, or 30% of the total) until the memory use goes up or 120 s pass. Each GPU then cools down for 30 s.
- Order: higher priority first, then first come first served. A job that does not fit is skipped and later jobs can go first (backfill). A job that waits more than 30 minutes holds its place.

### Estimated remaining time

Optional. `gpuq add --eta 6h` sets the expected run time, and the countdown starts when the job starts. `gpuq eta <id> 3h` corrects it at any time.
A job can report its own estimate with `gpuq eta $GPUQ_TASK_ID 45m`.
`gpuq status` shows the remaining time, or `超时` (overdue) when it has passed; `status --json` has `remaining_sec`.
It does not change the placement order or exempt a job from idle reclaim. Overdue jobs are only stopped when preemption is on.

### Overdue preemption

Off by default (`preempt`). When it is on, a job that is overdue by more than its grace gives up its GPU, but only when another job needs it.
The grace is `preempt_ratio` (50%) of the estimate, at least 1 h and at most 12 h. A job that is overdue and has been idle for `preempt_idle_after` (1 h) does not get the grace.

- A job is stopped only for a queued job that has waited `preempt_queue_wait` (30 min), has the same or a higher priority, cannot start on any current GPU, and would fit after this one job stops.
- One job stops at a time, the one with the largest overdue / estimate first. GPUs shared with other jobs do not count as freed.
- The job gets TERM, then `preempt_kill_grace` (120 s) to save a checkpoint, then KILL. It ends as `killed` with the reason in the note. It is not queued again.
- Jobs without an estimate, and jobs exempt from idle reclaim by `idle_exempt_names` or `GPUQ_NO_RECLAIM=1`, are never preempted.

`gpuq eta <id> <time>` extends the estimate. Set `preempt_dry_run` first to see in `daemon.log` which jobs would be stopped.

### Idle reclaim

Off by default (`idle_reclaim`). When it is on, each round, before placing jobs, the daemon tracks the GPU utilization of every running job.
A job becomes idle when its mean utilization stays ≤ `idle_max_util` with no sample above `idle_peak_util`; a busy sample resets the count.
An idle job is stopped (TERM, then KILL after `kill_grace`) when it has been idle for `idle_duration` and a job that has waited `idle_queue_wait` is blocked by its GPU,
or when it has been idle for `idle_force_after`. The job ends as `killed`, and `gpuq show` / `gpuq status -a` show the reason in the note.
Jobs are exempt during `idle_grace` after start, on GPUs below `idle_min_mem`, when their name matches `idle_exempt_names`, or when they were added with `-e GPUQ_NO_RECLAIM=1`.
Set `idle_reclaim_dry_run` first to see in `daemon.log` which jobs would be stopped.

## Multiple machines

The daemon runs on one machine. It starts jobs on that machine directly and on other machines over SSH:

```bash
gpuq host add node2 --ssh node2            # needs password-less SSH from the daemon machine
gpuq host add node3 --ssh node3 --users root
```

All machines must mount `GPUQ_HOME` at the same path. Job logs are on the shared disk, so you can read them from any machine.

## Configuration

`$GPUQ_HOME/config.json` holds the threshold, poll interval, reservations and cooldown.
The daemon reads it again every round, so changes apply at once.

| Key | Default | Meaning |
| --- | --- | --- |
| `mem_threshold` | 0.30 | A GPU accepts jobs below this used-memory fraction |
| `poll_interval` | 10 | Seconds between scheduling rounds |
| `reserve_ttl` | 120 | Maximum seconds a reservation stays |
| `cooldown` | 30 | Seconds a GPU waits after it gets a job |
| `starve_after` | 1800 | Seconds after which a waiting job holds its place |
| `service` | `{}` | Optional `start` / `stop` / `status` shell commands, for example for supervisord |
| `owner_path_patterns` | `["^/home/([A-Za-z][A-Za-z0-9_.-]+)"]` | For root submissions without `-u` or `$GPUQ_USER`: regexes on the current directory; group 1 is the owner name |
| `owner_skip` | `["gpuq", "data", …]` | Names that `owner_path_patterns` must not return |
| `idle_reclaim` | false | Stop running jobs that hold a GPU but leave it idle (see [Idle reclaim](#idle-reclaim)) |
| `idle_reclaim_dry_run` | false | Only log which jobs would be stopped |
| `idle_max_util` / `idle_peak_util` | 5 / 20 | A job is idle while its mean GPU utilization is ≤ 5% and no sample is > 20% |
| `idle_min_samples` | 6 | Minimum idle samples before a job counts as idle |
| `idle_grace` | 3600 | Seconds after start during which a job is never idle |
| `idle_duration` | 21600 | Idle seconds after which a job is stopped when a queued job needs its GPU |
| `idle_force_after` | 86400 | Idle seconds after which a job is stopped even with an empty queue (0 = off) |
| `idle_queue_wait` | 1800 | A queued job must wait this long before it counts as demand |
| `idle_min_mem` | 0.30 | GPUs with less effective used memory are not reclaimed |
| `idle_exempt_names` | `[]` | Regexes on job names that are never reclaimed or preempted (for example long-running services) |
| `preempt` | false | Stop overdue jobs when a queued job needs their GPU (see [Overdue preemption](#overdue-preemption)) |
| `preempt_dry_run` | false | Only log which job would be stopped |
| `preempt_ratio` / `preempt_min_grace` / `preempt_max_grace` | 0.5 / 3600 / 43200 | Grace = estimate × ratio, limited to this range in seconds |
| `preempt_idle_after` | 3600 | Idle seconds after which an overdue job loses its grace |
| `preempt_queue_wait` | 1800 | Seconds a queued job must wait before it can preempt |
| `preempt_kill_grace` | 120 | Seconds between TERM and KILL |
| `preempt_settle` | 60 | Seconds to wait after any job was killed before preempting another |

## Security model

- The queue database is world-writable. To stop one user from posing as another, each submission writes a stamp file in `$GPUQ_HOME/stamps/` (sticky directory). The stamp holds a digest of the job, and the submitting account owns it. The daemon checks the owner and the digest before it starts a job.
- When the daemon runs as root, it starts jobs from other accounts with `runuser -u <user>`.

## Operations

- Daemon log: `$GPUQ_HOME/daemon.log`. Job directory: `$GPUQ_HOME/tasks/<id>/` (`run.sh`, `out.log`, `rc`).
- Running jobs continue when the daemon restarts. The daemon finds them again by PID and process start time.
- To keep the daemon running, use a process manager such as supervisord or systemd, and put the commands in `service` in `config.json`.

## Tests

```bash
python3 tests/test_gpuq.py         # no GPU needed; uses a fake GPU provider
```

See [docs/design.md](docs/design.md) for the design.

## License

MIT
