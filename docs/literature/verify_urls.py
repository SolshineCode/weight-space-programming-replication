import re,json,urllib.request,concurrent.futures as cf,html,time,sys
txt=open('RELATED_WORK.md').read().split('## Suggested BibTeX')[0]
ents=[]
for m in re.finditer(r'^\d+\.\s+\*\*(.+?)\*\*\s+[—-]\s+\*(.+?)\*\.?(.*?)URL:\s*(https?://\S+?)[\s\]`)]',txt,flags=re.M|re.S):
    ents.append({'authors':m.group(1),'title':m.group(2).strip(),'url':m.group(4).rstrip('.,;`'),'tail':m.group(3)[:120]})
print('entries parsed',len(ents),file=sys.stderr)
def words(t): return [w for w in re.findall(r'[a-z0-9]+',t.lower()) if len(w)>3]
def chk(e):
    time.sleep(0.4)
    try:
        req=urllib.request.Request(e['url'],headers={'User-Agent':'Mozilla/5.0 (research-citation-check)'})
        with urllib.request.urlopen(req,timeout=25) as r:
            body=r.read(400000).decode('utf-8','ignore'); status=r.status
    except Exception as ex:
        return {**e,'status':str(ex)[:60],'match':None}
    body=html.unescape(re.sub(r'<[^>]+>',' ',body)).lower()
    ws=words(e['title']); hit=sum(w in body for w in ws)/max(1,len(ws))
    return {**e,'status':status,'match':round(hit,2)}
with cf.ThreadPoolExecutor(4) as ex: res=list(ex.map(chk,ents))
json.dump(res,open('url_check.json','w'),indent=1)
ok=[r for r in res if r['status']==200]; strong=[r for r in ok if r['match'] is not None and r['match']>=0.7]
print('parsed',len(res),'HTTP200',len(ok),'title words >=70% on page',len(strong))
print('NOT 200:',[(r['url'][:60],r['status']) for r in res if r['status']!=200][:15])
print('LOW MATCH:',[(r['title'][:50],r['match']) for r in ok if r['match']<0.7][:20])
