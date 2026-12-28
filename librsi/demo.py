"""A CPU-only protocol check. No benchmark tasks or model weights are used."""
import argparse
from .operator_v1.schedule import execute

def demo(output):
    def propose(agent, tasks, memory, spec):
        t = spec['round']
        usage = {'units': spec['limit']}
        if t==3:
            return None, t, usage
        if spec['method']=='rerest':
            agent.update(checkpoint=f'm{t}', pool=f'd{t}')
        else:
            agent.update(harness=f'h{t}')
        return agent, t, usage

    def evaluate(agent,tasks,stage):
        success = agent['checkpoint']=='m1'
        return [dict(task_id=row['task_id'], resolved=success) for row in tasks]

    rows = {s:[dict(task_id=s,category='fixture')] for s in ('improve','selection','audit')}
    return execute(initial=dict(checkpoint='m0',harness='h0',pool='d0'),
                   schedule=['rerest','gepa']*3,operators=dict(rerest=propose,gepa=propose),
                   evaluate=evaluate,benchmark='fixture',rows=rows,seed=42,output=output)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',help='New trace directory')
    print(demo(parser.parse_args().output))
