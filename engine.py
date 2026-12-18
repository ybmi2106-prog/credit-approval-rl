"""Project 3: official Gymnasium Blackjack-v1 only; credit approval is a conceptual analogy."""
from pathlib import Path
import argparse, csv, json, platform
import numpy as np
import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

ENV_ID = "Blackjack-v1"
ALPHA = 0.1
GAMMA = 1.0

def make_env():
    return gym.make(ENV_ID, natural=False, sab=False)

def state(obs):
    return int(obs[0]), int(obs[1]), int(obs[2])

def update(q, s, a, r, ns, done, alpha=ALPHA, gamma=GAMMA):
    target = r if done else r + gamma * np.max(q[ns])
    q[s + (a,)] += alpha * (target - q[s + (a,)])

def train(episodes=100_000, seed=42):
    env = make_env()
    rng = np.random.default_rng(seed + 1)
    q = np.zeros((32, 11, 2, 2), dtype=float)
    visits = np.zeros_like(q, dtype=int)
    history = []
    try:
        for i in range(episodes):
            obs, _ = env.reset(seed=seed if i == 0 else None)
            s = state(obs)
            eps = max(.05, 1 - .95 * i / (.90 * episodes))
            done = False
            total = 0.
            while not done:
                a = int(rng.integers(2)) if rng.random() < eps else int(np.argmax(q[s]))
                obs, r, terminated, truncated, _ = env.step(a)
                ns = state(obs); done = terminated or truncated
                update(q, s, a, r, ns, done)
                visits[s + (a,)] += 1
                total += r
                s = ns
            history.append((i+1, total, int(total == 1), eps))
    finally:
        env.close()
    return q, visits, np.array(history)

def evaluate(policy, n=20_000, seed=1_000_042):
    env = make_env()
    rng = np.random.default_rng(seed+1)
    rewards=[]; hits=actions=busts=0
    try:
        for i in range(n):
            obs,_=env.reset(seed=seed+i)
            done=False; total=0.; bust=False
            while not done:
                a=int(policy(state(obs),rng)); hits+=a; actions+=1
                obs,r,terminated,truncated,_=env.step(a)
                done=terminated or truncated
                total+=r
                bust |= bool(a==1 and terminated and obs[0]>21)
            rewards.append(total); busts+=int(bust)
    finally:
        env.close()
    arr=np.array(rewards)
    return dict(episodes=n,wins=int((arr==1).sum()),losses=int((arr==-1).sum()),draws=int((arr==0).sum()),
                mean_reward=float(arr.mean()),win_rate=float((arr==1).mean()),loss_rate=float((arr==-1).mean()),
                draw_rate=float((arr==0).mean()),bust_rate=busts/n,hit_rate=hits/actions)

def decision(q,visits,obs,min_visits=10,opt_out=False,cap_reached=False):
    """Illustrative guard, separate from frozen greedy evaluation. Stop/review if unsupported."""
    if opt_out: return 0,"opt_out"
    if cap_reached: return 0,"exposure_cap"
    if not isinstance(obs,(tuple,list)) or len(obs)!=3 or not all(isinstance(v,(int,np.integer,bool)) for v in obs):
        return 0,"invalid_state"
    p,d,ace=state(obs)
    if not (4<=p<=21 and 1<=d<=10 and ace in (0,1)) or (ace and p<12):
        return 0,"invalid_state"
    if visits[p,d,ace].min()<min_visits:
        return 0,"low_support_review"
    return int(np.argmax(q[p,d,ace])),"learned_policy"

def stability(q1,q2,panel):
    if not panel: raise ValueError("fixed state panel must not be empty")
    return float(np.mean([np.argmax(q1[s])==np.argmax(q2[s]) for s in panel]))

def monitor(current,reference,agreement,min_n=1000):
    """Illustrative alert rules; no claim of calibrated production limits."""
    if current["episodes"]<min_n:return "insufficient_feedback"
    if current["bust_rate"]>reference["bust_rate"]+.05:return "pause_and_review"
    if (current["mean_reward"]<reference["mean_reward"]-.05
        or current["win_rate"]<reference["win_rate"]-.05 or agreement<.90):return "investigate_retraining"
    return "normal"

def run(episodes=100000,n=20000,seed=42,out="results"):
    if episodes<5000 or n<2: raise ValueError("use at least 5000 training episodes and 2 evaluation episodes")
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    q,v,h=train(episodes,seed); eval_seed=seed+1_000_000
    metrics={"random":evaluate(lambda s,r:r.integers(2),n,eval_seed),
             "q_learning":evaluate(lambda s,r:np.argmax(q[s]),n,eval_seed)}
    for m in metrics.values():
        assert m["wins"]+m["losses"]+m["draws"]==n
        assert np.isclose(m["mean_reward"],(m["wins"]-m["losses"])/n)
    assert np.isfinite(q).all() and np.abs(q).max()<=1.00001
    k=5000
    first=h[:k];last=h[-k:]
    block_size=10000 if episodes%10000==0 else 5000
    blocks=[dict(episode=int(h[i:i+block_size][-1,0]),mean_reward=float(h[i:i+block_size,1].mean()),win_rate=float(h[i:i+block_size,2].mean())) for i in range(0,len(h),block_size)]
    panel=[tuple(int(i) for i in s) for s in np.argwhere(v.min(axis=-1)>=10)]
    meta=dict(environment=ENV_ID,backend="official Gymnasium",gymnasium_version=gym.__version__,natural=False,sab=False,python=platform.python_version(),numpy=np.__version__,training_episodes=episodes,evaluation_episodes=n,training_seed=seed,evaluation_seed_start=eval_seed,alpha=ALPHA,gamma=GAMMA,epsilon_schedule="linear 1.00 to 0.05 over first 90%, then 0.05",window=5000,first_window={"mean_reward":float(first[:,1].mean()),"win_rate":float(first[:,2].mean())},last_window={"mean_reward":float(last[:,1].mean()),"win_rate":float(last[:,2].mean())},metrics=metrics,blocks=blocks,visited_states=int((v.sum(axis=-1)>0).sum()),supported_states=len(panel))
    np.savez_compressed(out/"policy.npz",q=q,visits=v,panel=np.array(panel))
    (out/"metrics.json").write_text(json.dumps(meta,indent=2)+"\n")
    with (out/"training_history.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["episode","reward","win","epsilon"]);w.writerows(h)
    with (out/"evaluation.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["policy",*metrics["random"].keys()]);w.writeheader()
        for name,m in metrics.items():w.writerow(dict(policy=name,**m))
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,"font.size":11})
    for j,key,label in [(1,"average_reward","Average episode reward"),(2,"win_rate","Win rate (%)")]:
        y=np.convolve(h[:,j],np.ones(k)/k,"valid")
        if j==2:y*=100
        x=np.arange(k,episodes+1)
        fig,ax=plt.subplots(figsize=(10.5,4.6))
        ax.plot(x,y,color="#007F80",lw=2)
        ax.set(title=f"Official Gymnasium Blackjack-v1: {label}",xlabel="Training episode",ylabel=label)
        ax.grid(alpha=.22); ax.set_xlim(k,episodes)
        if j==1:ax.axhline(0,color="#7A8F95",ls="--",lw=1)
        fig.tight_layout();fig.savefig(out/(key+".png"),dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4.9),sharey=True)
    cmap=ListedColormap(["#CAD8E4","#007F80","#E2E4E6"])
    for ace,ax in enumerate(axs):
        vals=np.where(v[12:22,1:11,ace,:].min(axis=-1)>=10,np.argmax(q[12:22,1:11,ace,:],axis=-1),2)
        ax.imshow(vals,origin="lower",aspect="auto",cmap=cmap,vmin=0,vmax=2)
        ax.set_xticks(range(10),["A",*map(str,range(2,11))]);ax.set_yticks(range(10),range(12,22)); ax.set_xlabel("Dealer visible card");ax.set_title("Usable ace" if ace else "No usable ace")
    axs[0].set_ylabel("Player sum")
    fig.suptitle("Greedy action map | official Gymnasium")
    fig.legend(handles=[Patch(color=cmap.colors[i],label=x) for i,x in enumerate(["Stop","Continue","Low support"])],loc="lower center",ncol=3)
    fig.tight_layout(rect=(0,.08,1,.93));fig.savefig(out/"policy_map.png",dpi=180);plt.close(fig)
    return meta

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--episodes",type=int,default=100000);p.add_argument("--evaluation-episodes",type=int,default=20000)
    p.add_argument("--seed",type=int,default=42);p.add_argument("--out",default="results")
    a=p.parse_args()
    print(json.dumps(run(a.episodes,a.evaluation_episodes,a.seed,a.out),indent=2))
