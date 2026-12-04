"""Metadata-only suffix planning and stock native pin reclamation."""
import time,threading

def need(ok,msg):
    if not ok:raise RuntimeError(msg)

def suffix(rows,host_size,allowed,minimum):
    # Stop at the first unrelated, mutable, or live owner; never skip rows.
    need(len({r['module_id'] for r in rows})==len(rows),'duplicate native owners')
    end=host_size;size=0;selected=[]
    for r in reversed(rows):
        if r['kind']!='dit' or r['module_id'] not in allowed:break
        need(r['valid'] and r['size']>0 and r['offset']>=0 and r['offset']+r['size']==end,'unsafe native suffix geometry')
        selected.append(r);size+=r['size'];end=r['offset']
        if size>=minimum:break
    return selected

def retire(v75,allowed,available,sync,global_pins,pending,minimum):
    need(v75.owner==threading.get_ident() and v75.v4.owner==v75.owner,'foreign V75 retirement scope')
    need(len(v75.builds)==1 and v75.builds[0]['success'],'AdaLN cache not yet verified')
    patcher,state=v75.state();before=v75.inventory(state)
    if pending():return dict(released_bytes=0,reason='native cast lease present',ram_before=available(),ram_after=available())
    rows=before['weights-fast']['rows'];chosen=suffix(rows,before['weights-fast']['host_size'],allowed,minimum)
    if not chosen:return dict(released_bytes=0,reason='no eligible native suffix',ram_before=available(),ram_after=available())
    size=sum(r['size'] for r in chosen);registered=sum(r['size'] for r in chosen if r['registered']);ram_before=available();t=time.perf_counter()
    sync()
    need(not pending() and v75.state()[0] is patcher and v75.state()[1] is state,'native ownership changed before retirement')
    need(v75.inventory(state)==before,'native pin inventory changed during drain')
    total=global_pins()
    need(total>=registered and before['weights-fast']['registered_bytes']==sum(r['size'] for r in rows if r['registered']),'native registered accounting')
    try:released=patcher.partially_unload_ram(size,subsets=['weights-fast'])
    except BaseException as e:raise RuntimeError('native suffix retirement failed; no retry') from e
    need(released==size and global_pins()==total-registered,'native retirement accounting')
    after=v75.inventory(state)
    a=after['weights-fast'];b=before['weights-fast']
    need(a['rows']==rows[:-len(chosen)] and a['host_size']==chosen[-1]['offset'] and a['registered_bytes']==b['registered_bytes']-registered,'native suffix changed unexpected allocation')
    need(all(after[s]==before[s] for s in ('weights','weights-loaded')),'foreign native subset changed')
    return dict(released_bytes=released,registered_bytes=registered,ram_before=ram_before,ram_after=available(),seconds=time.perf_counter()-t,owners=chosen,native_before=b['host_size'],native_after=a['host_size'])
