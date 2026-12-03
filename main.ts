import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const S = 72, CAP = S * S;
const f = new Uint8Array(CAP), b = new Uint8Array(CAP);
const ok = new Uint8Array(CAP), empty = new Uint8Array(S);
const diff = new Int16Array(S + 1), prefix = new Uint8Array(S);
let work = 0, limit = 0;

function intersect(a: Uint8Array, cells: number[], clues: number[]) {
  const n = cells.length, m = clues.length, end = n * S + m;
  work += (n + 1) * (m + 1);
  f.fill(0,0,end+1); b.fill(0,0,end+1);
  prefix[0] = 0;
  for (let i=0; i<n; i++) prefix[i+1] = prefix[i] + Number(a[cells[i]] === 1);
  for (let i=n-1; i>=0; i--) for (let j=0; j<m; j++) {
    const e = i + clues[j];
    ok[i*S+j] = Number(e<=n && prefix[e]===prefix[i] && (e===n || a[cells[e]]!==2));
  }
  b[end]=1;
  for (let i=n-1; i>=0; i--) for (let j=m; j>=0; j--) {
    const k=i*S+j, e=i+clues[j];
    b[k] = (a[cells[i]]!==2 && b[k+S]) || (j<m && ok[k] && b[Math.min(e+1,n)*S+j+1]) ? 1 : 0;
  }
  if (!b[0]) return -1;
  empty.fill(0,0,n); diff.fill(0,0,n+1);
  f[0]=1;
  for (let i=0; i<n; i++) for (let j=0; j<=m; j++) {
    const k=i*S+j;
    if (!f[k]) continue;
    if (a[cells[i]]!==2 && b[k+S]) { f[k+S]=1; empty[i]=1; }
    if (j<m && ok[k]) {
      const e=i+clues[j], dest=Math.min(e+1,n)*S+j+1;
      if (b[dest]) { f[dest]=1; diff[i]++; diff[e]--; if(e<n) empty[e]=1; }
    }
  }
  let inserted=0, overlap=0;
  for (let i=0; i<n; i++) {
    overlap += diff[i];
    if (!a[cells[i]] && (!overlap || !empty[i])) {
      a[cells[i]]=overlap?2:1; inserted++;
    }
  }
  return inserted;
}

function solve(w: number,h: number,clues: number[][]) {
  const axes=clues.map((_,l)=>Array.from({length:l<h?w:h},(_,i)=>l<h?l*w+i:i*w+l-h));
  const lineOf = axes.map((line,l)=>line.map(p=> l<h?h+p%w:Math.floor(p/w)));
  const area=w*h;
  work=0; limit=43_000_000 + area*22_000;
  let best=new Uint8Array(area), most=-1;
  function propagate(a:Uint8Array,todo:number[]) {
    const marks=new Uint8Array(w+h);
    for(const l of todo) marks[l]=1;
    for(let i=0;i<todo.length;i++) {
      const l=todo[i]; marks[l]=0;
      const line=axes[l], old=line.map(p=>a[p]);
      const changed=intersect(a,line,clues[l]);
      if(changed<0)return false;
      if(changed)for(let k=0;k<line.length;k++) if(!old[k] && a[line[k]]) {
        const other=lineOf[l][k];
        if(!marks[other]){marks[other]=1;todo.push(other);}
      }
    }
    return true;
  }
  const linesAt=(p:number)=>[(p/w)|0,h+p%w];
  function hypotheses(a:Uint8Array,p:number) {
    const columns=linesAt(p), answers=[];
    for(const v of [2,1]){
      const next=a.slice(); next[p]=v;
      if(!propagate(next,columns.slice()))answers.push(null);
      else {
        let known=0;
        for(let i=0;i<area;i++) if(next[i])known++;
        answers.push({a:next,known});
      }
    }
    return answers;
  }
  function visit(start:Uint8Array):Uint8Array|null {
    let a=start;
    while(work<=limit) {
      const unknown = new Uint8Array(w+h);
      let known=0;
      for(let p=0;p<area;p++) if(a[p])known++; else{unknown[(p/w)|0]++;unknown[h+p%w]++;}
      if(known>most){most=known;best=a;}
      if(known===area) return a;
      const ranks: [number,number][]=[];
      for(let p=0;p<area;p++)if(!a[p]) {
        const row=(p/w)|0, col=h+p%w;
        // Short unresolved axes concentrate constraints; prefer a cell next to a boundary too.
        const contacts=Number(p>=w && a[p-w]>0)+Number(p+w<area && a[p+w]>0)+
          Number(p%w!==0 && a[p-1]>0)+Number((p+1)%w!==0 && a[p+1]>0);
        const score=unknown[row]*unknown[col] - (2*contacts);
        ranks.push([score,p]);
      }
      ranks.sort((x,y)=>x[0]-y[0] || x[1]-y[1]);
      let graded: ReturnType<typeof hypotheses> | null=null, choice=-Infinity, forced=false;
      const attempts=Math.min(ranks.length,known<area*0.8?6:4);
      for(let c=0;c<attempts && work<=limit;c++) {
        const tested=hypotheses(a,ranks[c][1]);
        const [filled,clear]=tested;
        if(!filled && !clear)return null;
        if(!filled||!clear){a=(filled??clear)!.a;forced=true;break;}
        if(filled.known===area)return filled.a;
        if(clear.known===area)return clear.a;
        const shared=a.slice(), todo:number[]=[];
        const pushed=new Uint8Array(h+w);
        for(let p=0;p<area;p++) if(!a[p] && filled.a[p] && filled.a[p]===clear.a[p]) {
          shared[p]=filled.a[p];
          for(const l of linesAt(p))if(!pushed[l]){pushed[l]=1;todo.push(l);}
        }
        if(todo.length){
          if(!propagate(shared,todo))return null;
          a=shared; forced=true; break;
        }
        const q=3*(Math.min(filled.known,clear.known)-known)+(Math.max(filled.known,clear.known)-known);
        if(q>choice){choice=q;graded=tested;}
      }
      if(forced)continue;
      if(!graded)return null;
      graded.sort((l,r)=>r!.known-l!.known);
      for(const candidate of graded) {
        if(work>limit)break;
        const found=visit(candidate!.a);
        if(found)return found;
      }
      return null;
    }
    return null;
  }
  const start=best.slice();
  return (propagate(start,axes.map((_,l)=>l)) && visit(start)) || best;
}

const input=process.env.MAKEFUN_INPUT_DIR??'/input';
const output=process.env.MAKEFUN_OUTPUT_DIR??'/output';
for(const id of readdirSync(input).filter(s=>/^i[0-9]+$/.test(s)).sort()) {
  const lines=readFileSync(join(input,id,'puzzle.txt'),'utf8').split(/\r?\n/);
  const [w,h]=lines[0].trim().split(/\s+/).map(Number);
  const clues=lines.slice(1,1+h+w).map(s=>s.trim().split(/\s+/).map(Number).filter(n=>n>0));
  const a=solve(w,h,clues);
  let result='';
  for(let y=0;y<h;y++) {
    for(let x=0;x<w;x++) result+=a[y*w+x]===2?'#':'.';
    result+='\n';
  }
  const to=join(output,id);
  mkdirSync(to,{recursive:true});
  writeFileSync(join(to,'solution.txt'),result);
}
