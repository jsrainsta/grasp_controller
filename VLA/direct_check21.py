from features21 import *
from vla_v11_worker import Policy
from unittest.mock import patch
if __name__=="__main__":
    p=Policy(ROOT/'training/V1.1_first_frame_20261210_run2',ROOT/'training/V1.0_20261210_refined',ROOT/'models/latest/smolvla-medarm',ROOT/'models/smolvlm2-4cde9d2',root=ROOT,versions=('2.1-direct',))
    rows=[r for r in read(DIR/'near_data.json') if r['split']=='test']
    results=[]
    with patch('policy21.Policy21.near',side_effect=AssertionError):
        for r in rows:
            result=p.process(dict(stage='near',raw=True,image=r['image'],state=r['state'],instruction=r['instruction']),'2.1-direct')
            results.append(dict(image=r['image'],**result))
    (DIR.parent/'direct21_results.json').write_text(json.dumps(results),encoding='utf8')
    with patch('policy21.Policy21.near',return_value=dict(edge_cost=2.)):
        fallback=[p.process(dict(row,stage='near'),'2.1-direct') for row in rows]
        assert all(x['candidate']=='vision_without_edges21' for x in fallback)
    (DIR.parent/'direct21_fallback.json').write_text(json.dumps(fallback),encoding='utf8')
    print('fallback ok',fallback[0])
    print(p.process(dict(rows[0],stage='near'),'2.1-direct'))
