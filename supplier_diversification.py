import numpy as np
from scipy.optimize import minimize
def optimize_portfolio(suppliers, total_demand, max_risk=0.3):
    n=len(suppliers)
    costs=np.array([s["unit_cost"] for s in suppliers])
    risks=np.array([s["disruption_prob"] for s in suppliers])
    capacities=np.array([s["capacity"] for s in suppliers])
    corr=np.eye(n)*0.3+0.7*np.eye(n)
    cov=np.outer(risks,risks)*corr
    def objective(w):
        cost=np.dot(w,costs)*total_demand
        risk=np.sqrt(w@cov@w)
        return cost+risk*total_demand*50
    constraints=[{"type":"eq","fun":lambda w:np.sum(w)-1},
                 {"type":"ineq","fun":lambda w:capacities/total_demand-w}]
    bounds=[(0.05,cap/total_demand) for cap in capacities]
    x0=np.ones(n)/n
    res=minimize(objective,x0,bounds=bounds,constraints=constraints,method='SLSQP')
    alloc={suppliers[i]["name"]:{"share":round(res.x[i]*100,1),"units":round(res.x[i]*total_demand)} for i in range(n)}
    return {"allocation":alloc,"portfolio_risk":round(np.sqrt(res.x@cov@res.x)*100,1)}
if __name__=="__main__":
    s=[{"name":"China-A","unit_cost":8,"disruption_prob":0.08,"capacity":6000},
       {"name":"Mexico-B","unit_cost":11,"disruption_prob":0.03,"capacity":4000},
       {"name":"Vietnam-C","unit_cost":9,"disruption_prob":0.05,"capacity":5000}]
    print(optimize_portfolio(s,10000))
