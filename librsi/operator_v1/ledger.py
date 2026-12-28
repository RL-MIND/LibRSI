"""Local SQLite receipts: atomic concurrent reservation and resume deduplication.
Never place this database on pcache; export immutable snapshots there instead.
"""
import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from .protocol import digest

class LimitReached(RuntimeError):pass
class UncertainReceipt(RuntimeError):pass

class Receipts:
    def __init__(self,path,scope,limit):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        self.scope,self.limit=scope,limit
        with self.tx() as db:
            db.execute('CREATE TABLE IF NOT EXISTS scopes(scope TEXT PRIMARY KEY, cap INTEGER NOT NULL)')
            db.execute('INSERT OR IGNORE INTO scopes VALUES(?,?)',(scope,limit))
            if db.execute('SELECT cap FROM scopes WHERE scope=?',(scope,)).fetchone()[0]!=limit:raise ValueError('Budget changed on resume')
            db.execute('CREATE TABLE IF NOT EXISTS receipts(scope TEXT,id TEXT,request TEXT,units INTEGER,status TEXT,result TEXT,updated REAL,PRIMARY KEY(scope,id))')
    @contextmanager
    def tx(self):
        db=sqlite3.connect(self.path,timeout=30,isolation_level=None)
        try:
            db.execute('BEGIN IMMEDIATE');yield db;db.execute('COMMIT')
        except BaseException:
            db.execute('ROLLBACK');raise
        finally:db.close()
    def used(self):
        with self.tx() as db:return db.execute("SELECT COALESCE(SUM(units),0) FROM receipts WHERE scope=? AND status!='released'",(self.scope,)).fetchone()[0]
    def reserve(self,identity,request,units=1):
        if type(units) is not int or units<1:raise ValueError('Positive integer units required')
        h=digest(request)
        with self.tx() as db:
            prev=db.execute('SELECT request,units,status,result FROM receipts WHERE scope=? AND id=?',(self.scope,identity)).fetchone()
            if prev:
                if prev[0]!=h or prev[1]!=units:raise ValueError('Receipt identity reused for different work')
                if prev[2]!='released':return prev[2]
            used=db.execute("SELECT COALESCE(SUM(units),0) FROM receipts WHERE scope=? AND status!='released'",(self.scope,)).fetchone()[0]
            if used+units>self.limit:raise LimitReached(f'{used}+{units}>{self.limit}')
            db.execute('INSERT OR REPLACE INTO receipts VALUES(?,?,?,?,?,?,?)',(self.scope,identity,h,units,'reserved',None,time.time()))
            return 'reserved'
    def settle(self,identity,result,usable=True):
        with self.tx() as db:
            row=db.execute('SELECT status,result FROM receipts WHERE scope=? AND id=?',(self.scope,identity)).fetchone()
            if not row:raise ValueError('No reservation')
            encoded=json.dumps(result,ensure_ascii=False,sort_keys=True)
            status='settled' if usable else 'released'
            if row[0]=='settled':
                if row[1]!=encoded:raise ValueError('Completed receipt changed')
                return
            db.execute('UPDATE receipts SET status=?,result=?,updated=? WHERE scope=? AND id=?',(status,encoded,time.time(),self.scope,identity))
    def cached(self,identity):
        with self.tx() as db:row=db.execute('SELECT status,result FROM receipts WHERE scope=? AND id=?',(self.scope,identity)).fetchone()
        if not row:return None
        if row[0]=='settled':return json.loads(row[1])
        raise UncertainReceipt(identity+': reconcile in-flight execution before replay')
    def reserve_many(self,items):
        """Reserve a whole comparison atomically; never leave a half-dispatched group."""
        with self.tx() as db:
            new=[]
            for identity,request in items:
                h=digest(request)
                previous=db.execute('SELECT request,status FROM receipts WHERE scope=? AND id=?',(self.scope,identity)).fetchone()
                if previous and previous[0]!=h:raise ValueError('Changed batch reservation')
                if not previous or previous[1]=='released':new.append((identity,h))
            if len({i for i,_ in items})!=len(items):raise ValueError('Duplicate batch reservation ID')
            used=db.execute("SELECT COALESCE(SUM(units),0) FROM receipts WHERE scope=? AND status!='released'",(self.scope,)).fetchone()[0]
            if used+len(new)>self.limit:raise LimitReached('Whole comparison exceeds remaining feedback budget')
            for identity,h in new:db.execute('INSERT OR REPLACE INTO receipts VALUES(?,?,?,?,?,?,?)',(self.scope,identity,h,1,'reserved',None,time.time()))
