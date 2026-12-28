"""Fixed-side sampling. Repeats start only after the side's full roster is traversed."""
from .protocol import digest

def batch_rows(train,val,*,benchmark,method,iteration,batch):
    if not train or not val:raise ValueError('Both train and validation source sides required')
    if method=='rerest':n,k=(256,32) if benchmark=='bfcl' else (96,12)
    else:n,k=(50,5) if benchmark=='bfcl' else (12,2)
    def take(source,count,side):
        result=[];position=batch*count
        while len(result)<count:
            cycle,offset=divmod(position,len(source))
            order=sorted(source,key=lambda r:digest([benchmark,42,method,iteration,'sampling-'+side,cycle,r['task_id']]))
            chunk=order[offset:offset+count-len(result)];result.extend(chunk);position+=len(chunk)
        return result
    return take(train,n-k,'train')+take(val,k,'validation')
