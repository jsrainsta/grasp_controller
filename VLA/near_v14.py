"""Deterministic near head on frozen SmolVLA features."""
import numpy as np
import train_full_chain_v1 as v1


def extra(state, target):
    target = {'acyclovir':'med_003','hydrocortisone':'hydrocortisone_butyrate'}.get(target,target)
    if target not in v1.TARGETS[:3]:
        raise ValueError('Unsupported V1.4 box')
    tcp = v1.xyz_pitch(state, np.array([-0.84068807,-1.04867801,-1.92142276]))
    return np.r_[np.asarray(state[2:])/50, np.asarray(tcp)/20,
                 np.eye(3)[v1.TARGETS.index(target)]]


def prior(state,top,up):
    return np.asarray(top)-5*np.asarray(up)-extra(state,'med_003')[4:7]*20


def estimate(weights, features, state, target, top, up):
    z = np.r_[features,extra(state,target)]
    return prior(state,top,up)+(z-weights['mean']) @ weights['coef'] + weights['bias']


def movement(distance, gain):
    # Re-evaluate the remaining distance on every image. No step counter.
    d = np.asarray(distance,dtype=float)
    if d.shape!=(3,) or not np.isfinite(d).all():
        raise ValueError('Invalid distance')
    fraction = .55 if d[2] < -21 else 1.
    return (d * np.array([.45,.85,fraction])) * gain

