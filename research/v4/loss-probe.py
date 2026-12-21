"""Select two candidates on each side using only the four calibration histories."""
import csv,json,sys
from pathlib import Path
from collections import defaultdict
from operator import itemgetter
root=Path('research/v4')
scores={'up':defaultdict(float),'down':defaultdict(float)}
for r in csv.DictReader((root/'domain.csv').open()):
    if int(r['domain'])<4:
        side='up' if '_up_' in r['name'] else 'down'
        scores[side][int(r['slot'])]+=float(r['full_gain'])
top=[k for side in scores.values() for k,v in sorted(side.items(),key=itemgetter(1),reverse=True)[:2]]
print(top)
src=Path('research/v3/eval.cpp').read_text()
src=src[:src.index('    const char *questions')]+'''
    puts("slot,domain,predictions,nll");
    for(int i=0;i<4;i++) for(int slot:{0,'''+','.join(map(str,top))+'''}){
        check(!setenv("V4_TEST_SLOT",std::to_string(slot).c_str(),1));
        std::string input;
        std::ifstream f("results/v3/"+std::to_string(i)+".txt");
        check(f.good()); input.assign(std::istreambuf_iterator<char>(f),{});
'''+src[src.index('        llama_token ids'):src.index('            printf("nll')]+'''
            printf("%d,%d,%d,%.12g\\n",slot,i,n-1,loss);
            fflush(stdout);
        }
    }
'''+src[src.index('    llama_batch_ext_free'):]
if len(sys.argv)==1:
    Path('results/v4/loss.cpp').write_text(src)
elif len(sys.argv)==2:
    if top!=[22,84,91,70] or src.count('for(int i=0;i<4;i++)')!=1 or src.count('if(i<4)')!=1:
        raise ValueError('unexpected shortlist or probe')
    with Path(sys.argv[1]).open('x') as f:
        f.write(src.replace('for(int i=0;i<4;i++)','for(int i=4;i<8;i++)').replace('if(i<4)','if(i>=4)'))
else:
    raise ValueError('expected optional held-out probe destination')
