"""Reproducible, dimensionless Poisson benchmark; no facility-specific inputs."""
import json, math
from pathlib import Path
import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent

def train(seed=42):
    torch.manual_seed(seed); torch.set_num_threads(1)
    net=nn.Sequential(nn.Linear(1,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh(),nn.Linear(32,1)).double()
    def u(x): return x*(1-x)*net(x)
    def residual(x):
        x=x.detach().clone().requires_grad_(True)
        y=u(x); dy=torch.autograd.grad(y,x,torch.ones_like(y),create_graph=True)[0]
        d2=torch.autograd.grad(dy,x,torch.ones_like(dy),create_graph=True)[0]
        return d2+math.pi**2*torch.sin(math.pi*x)
    x=torch.linspace(0,1,66,dtype=torch.float64)[1:-1,None]
    opt=torch.optim.Adam(net.parameters(),lr=.004); hist=[]
    for i in range(1000):
        opt.zero_grad(); loss=residual(x).square().mean(); loss.backward(); opt.step()
        if i%10==0 or i==999: hist.append([i+1,loss.item()])
    opt2=torch.optim.LBFGS(net.parameters(),max_iter=150,line_search_fn='strong_wolfe',tolerance_grad=1e-10,tolerance_change=1e-13)
    def closure():
        opt2.zero_grad(); loss=residual(x).square().mean(); loss.backward();return loss
    opt2.step(closure)
    test=torch.linspace(0,1,501,dtype=torch.float64)[:,None]
    pred=u(test).detach().numpy().ravel(); xx=test.numpy().ravel(); exact=np.sin(np.pi*xx)
    rr=residual(test).detach().numpy().ravel()
    # Second-order central finite differences on independent 101-point mesh.
    grid=np.linspace(0,1,101); h=grid[1]-grid[0]; n=len(grid)-2
    mat=(2*np.eye(n)-np.eye(n,k=1)-np.eye(n,k=-1))/h**2
    fd=np.r_[0,np.linalg.solve(mat,np.pi**2*np.sin(np.pi*grid[1:-1])),0]
    err=pred-exact; hist.append([1001,float(residual(x).square().mean())])
    out=dict(seed=seed,collocation=64,parameters=sum(p.numel() for p in net.parameters()),history=hist,x=xx.tolist(),exact=exact.tolist(),prediction=pred.tolist(),error=err.tolist(),residual=rr.tolist(),fd_x=grid.tolist(),fd=fd.tolist(),metrics=dict(rmse=float(np.sqrt(np.mean(err**2))),max_error=float(np.max(abs(err))),residual_rmse=float(np.sqrt(np.mean(rr**2))),fd_rmse=float(np.sqrt(np.mean((fd-np.sin(np.pi*grid))**2))),initial_loss=hist[0][1],final_loss=hist[-1][1]))
    # Reproducible checks of exact enforced boundaries, loss reduction, and held-out grid.
    checks={'boundary conditions':abs(pred[0])+abs(pred[-1])<1e-12,'loss reduction':hist[-1][1]<hist[0][1]*1e-3,'solution accuracy':out['metrics']['rmse']<.01,'finite-difference benchmark':out['metrics']['fd_rmse']<.001,'finite residual':bool(np.isfinite(rr).all())}
    out['checks']={k:bool(v) for k,v in checks.items()}; assert all(checks.values()),checks
    (HERE/'results.json').write_text(json.dumps(out,separators=(',',':')))
    torch.save(net.state_dict(),HERE/'weights.pt'); print(out['metrics']);print(out['checks'])
    return out
if __name__=='__main__':train()
