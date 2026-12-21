"""Select two candidates on each side using only the four calibration histories."""
import csv,json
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
Path('results/v4/loss.cpp').write_text(src)
