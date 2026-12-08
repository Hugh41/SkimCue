"""Nonnegative, mass-conserving plant with capacity-limited collection."""

from dataclasses import dataclass

import numpy as np

import robot_model as tm


@dataclass(frozen=True)
class MassConfig:
    grid: int = 60
    observer_grid: int = 24
    diffusivity: float = .02
    capture: float = .12  # m²/s
    max_rate: float = .12  # normalized mass units/s/robot
    storage: float = 2.0  # normalized mass units/robot, no unloading


class MassPlant:
    def __init__(self,n,cfg):
        self.n=n;self.cfg=cfg;self.ds=3.0/n
        axis=(np.arange(n)+.5)*self.ds
        self.X,self.Y=np.meshgrid(axis,axis,indexing='ij')
    def initial(self):return 1.5*np.sin(np.pi*self.X/3.0)*np.sin(np.pi*self.Y/3.0)
    def masks(self,poses):return np.array([tm.body_mask(self.X,self.Y,self.ds,*p) for p in poses])
    def mass(self,c):return float(np.sum(c)*self.ds**2)
    def transport(self,c,dt,velocity=(0.,0.)):
        # Interior face fluxes; boundary face fluxes identically zero.
        u,v=velocity;D=self.cfg.diffusivity;h=self.ds
        if dt*(4*D/h**2+(abs(u)+abs(v))/h)>1+1e-12:raise ValueError('Positivity CFL violated')
        fx=-D*np.diff(c,axis=0)/h+u*(c[:-1] if u>=0 else c[1:])
        fy=-D*np.diff(c,axis=1)/h+v*(c[:,:-1] if v>=0 else c[:,1:])
        out=c.copy();out[:-1]-=dt/h*fx;out[1:]+=dt/h*fx
        out[:,:-1]-=dt/h*fy;out[:,1:]+=dt/h*fy
        return out
    def step(self,c,poses,capacity,dt,source=None,velocity=(0.,0.)):
        a=self.masks(poses);readings=np.sum(a*c,axis=(1,2))*self.ds**2
        out=self.transport(c,dt,velocity)
        if source is not None:
            if np.min(source)<0:raise ValueError('Source must be nonnegative')
            out=out+dt*source
        proposed=dt*self.cfg.capture*a*out
        wanted=proposed.sum(axis=(1,2))*self.ds**2
        limits=np.minimum(self.cfg.max_rate*dt,np.maximum(capacity,0))
        proposed*=np.minimum(1,limits/np.maximum(wanted,1e-300))[:,None,None]
        total=proposed.sum(axis=0)
        # Share finite cell mass between overlapping collectors simultaneously.
        proposed*=np.minimum(1,out/np.maximum(total,1e-300))[None]
        removed=proposed.sum(axis=(1,2))*self.ds**2
        out=out-proposed.sum(axis=0)
        if np.min(out)<-1e-12:raise AssertionError('Negative concentration')
        return out,readings,removed,np.maximum(0,capacity-removed)
