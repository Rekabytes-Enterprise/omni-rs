#!/bin/sh
# tmux session "watch" for omni serve on rkb:
#   left         dashboard (GPU, RAM, speed, health) from ~/omni-dash.py
#   top right    omni server log
#   bottom right GPU driver errors (empty = good)
# Mouse on: the wheel scrolls a panel (q leaves scrolling) instead of typing
# arrow keys into it. stty -echo: stray keys never show up in the panels.
# Ctrl-b d leaves it running; run this script again to come back.
quiet="stty -echo -icanon 2>/dev/null;"

setup() {
  tmux set-option -t watch mouse on
  tmux set-option -t watch history-limit 20000
  tmux set-option -t watch status-style "bg=colour236,fg=colour250"
  tmux set-option -t watch status-left " #[bold,fg=colour211]omni watch#[default]  "
  tmux set-option -t watch status-right "#[fg=colour245]Ctrl-b d to leave · wheel scrolls, q returns "
  tmux set-option -w -t watch:0 pane-border-status top
  tmux set-option -w -t watch:0 pane-border-format " #[bold]#{pane_title} "
  tmux set-option -w -t watch:0 pane-active-border-style "fg=colour211"
  tmux set-option -w -t watch:0 pane-border-style "fg=colour238"
  tmux set-option -w -t watch:0 allow-set-title off
  tmux set-option -w -t watch:0 main-pane-width 60%
  tmux select-layout -t watch:0 main-vertical
  tmux select-pane -t watch:0.0 -T "Dashboard: GPU · RAM · speed · health"
  tmux select-pane -t watch:0.1 -T "Server log: each request, tokens/s"
  tmux select-pane -t watch:0.2 -T "GPU driver errors (empty = good; Xid 79 = GPU off the bus)"
  tmux select-pane -t watch:0.1
}

if tmux has-session -t watch 2>/dev/null; then
  setup
  exec tmux attach -t watch
fi
tmux new-session -d -s watch -n omni "$quiet python3 ~/omni-dash.py"
tmux split-window -t watch "$quiet journalctl --user -u omni-serve -f -n 30 -o cat"
tmux split-window -t watch "$quiet journalctl -k -f -n 5 | grep -i --line-buffered \"xid\|nvrm\""
setup
exec tmux attach -t watch
