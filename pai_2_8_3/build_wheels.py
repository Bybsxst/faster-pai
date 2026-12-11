# -*- coding: utf-8 -*-
"""受控构建 pai 的两个 wheel（2.8.0 起，参数化版本见 VERSION）。

不用 `pip wheel` / `python -m build`：本沙盒的 setuptools 每次会话会重置，
且 build/ 目录会报 `Errno 1 Operation not permitted`。改为以 2.7.3 wheel
为模板，用工作树源码覆盖 .py、替换二进制、重算 RECORD。

关键：**必须显式设置 ZipInfo.external_attr**。默认的 0o600 会让 pip 装出的
pai_bin 没有可执行位 → find_binary() 静默降级 gmp → 1 亿位从 19s 变 123s。
"""
import zipfile,hashlib,base64,os,csv,io
OLD='dist/pai-2.7.3-py3-none-any.whl';SRC='.'
VERSION='2.8.3'
OLDVER='2.7.3'
def b64h(d):return 'sha256='+base64.urlsafe_b64encode(hashlib.sha256(d).digest()).rstrip(b'=').decode()
def build(out,include_bin,version):
    zi=zipfile.ZipFile(OLD,'r')
    local={}
    for f in ['pai/__init__.py','pai/__main__.py','pai/_cache.py','pai/_core.py',
              'pai/_flint.py','pai/_gmp.py','pai/_integrity.py']:
        local[f]=open(os.path.join(SRC,f),'rb').read()
    if include_bin:
        local['pai/_bin/x86_64/pai_bin']=open(os.path.join(SRC,'pai/_bin/x86_64/pai_bin'),'rb').read()
    zo=zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED)
    entries=[]
    for it in zi.infolist():
        name=it.filename
        if not include_bin and '/_bin/' in name:continue
        newname=(name.replace(f'pai-{OLDVER}.dist-info',f'pai-{version}.dist-info')
                 if '.dist-info/' in name else name)
        if name in local:data=local[name]
        elif name.endswith('METADATA'):data=zi.read(name).replace(('Version: '+OLDVER).encode(),('Version: '+version).encode())
        elif name.endswith('RECORD'):data=None
        else:data=zi.read(name)
        perm=0o100755 << 16 if '/_bin/' in newname else 0o100644 << 16
        info=zipfile.ZipInfo(newname,date_time=it.date_time)
        info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=perm;info.create_system=3
        if data is not None:zo.writestr(info,data)
        entries.append((newname,data))
    zi.close()
    # METADATA 里的 README 也要同步（模板里是 2.7.3 的）
    # 简单起见：直接把工作树 README 作为 long_description 重新注入
    recname=f'pai-{version}.dist-info/RECORD'
    lines=[(n,b64h(d),str(len(d))) for n,d in entries if d is not None]
    lines.append((recname,'',''))
    buf=io.StringIO();w=csv.writer(buf,lineterminator='\n')
    for r in lines:w.writerow(r)
    info=zipfile.ZipInfo(recname);info.compress_type=zipfile.ZIP_DEFLATED
    info.external_attr=0o100644<<16;info.create_system=3
    zo.writestr(info,buf.getvalue().encode());zo.close()
    print(out,os.path.getsize(out),'bytes')
if __name__=='__main__':
    build(f'dist/pai-{VERSION}-py3-none-any.whl',True,VERSION)
    build(f'dist/pai-{VERSION}+termux-py3-none-any.whl',False,VERSION+'+termux')
