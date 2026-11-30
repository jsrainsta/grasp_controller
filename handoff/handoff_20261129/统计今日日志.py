"""按北京时间和 run_id 汇总主控结果，保留逐轮证据。仅读取日志。"""
import ast
import collections
import csv
import datetime as dt
import json
import pathlib
import re
import shutil

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / 'k210_camera' / 'controller_results'
TZ = dt.timezone(dt.timedelta(hours=8))
DAY = '2026-11-29'

def grasp_outcome(d, log):
    """日报口径：夹到即成功，保留程序结果；不把未通过验收等同于没夹到。"""
    if d['run_id'] == '297e1d49357342798cff3b4d4b3cbd4c':
        return '成功', '用户现场确认实际夹住药盒；程序因回读492不在持物区间480～485内报错，本统计计成功并保留该情况'
    if '闭爪后夹爪及臂姿反馈稳定' in log:
        return '成功', '日志记录闭爪后夹爪及臂姿稳定；按夹到即成功口径计入，不要求试提或视觉验收通过'
    if '稳定持物区间' in (d.get('error') or ''):
        return '待现场确认', '已经闭爪，但492不在当轮持物区间；不能仅凭这一门槛判定实际没夹住，等待现场确认'
    if d['status'] == 'interrupted':
        return '中断', '没有记录到夹取完成'
    return '失败', '日志在完成闭爪持物记录之前停止'

def classify(d):
    e = d.get('error') or ''
    if d['status'] == 'interrupted': return '运行被中断', '非故障：中断来源未记录', '主控记录 interrupted，未记录异常原因'
    if '通信失败' in e: return '运动后串口通信失败', '未解决', '运动结果未知；未取得有效位置反馈'
    if '10061' in e: return 'HTTP连接被拒绝', '后续连接恢复；根因未确认', '连接端点拒绝连接，尚未进入拍照和抓取'
    if '到位反馈超时' in e:
        errors = re.search(r"'target_errors': (\{[^}]+\})", e)
        return '到位反馈超时', '已调整5号容差，待针对性验证', '有效回读存在；末次关节误差=' + (errors.group(1) if errors else '未提取')
    if 'PregraspPathUnavailable' in e: return '预接近规划无解', '未解决', '候选路径的执行余量不足；不等同于已证明硬件绝对不可达'
    if '可靠板位姿' in e: return '标定板位姿不可靠', '未解决（间歇出现）', 'insufficient_spatial_marker_support；编码标记空间支持及角点回退未通过'
    if '前后关节反馈不稳定' in e: return '拍照前后关节不稳定', '未解决（单次记录）', '照片对应的前后关节反馈不稳定，未用于定位'
    if '边界拟合失败' in e: return '药盒边界拟合失败', '未解决（单次记录）', '完整盒边支持不足；抬高后标定板位姿差0.56cm、1.22度'
    if '试提图未测得可靠的盒边位姿' in e: return '试提视觉验收失败', '未解决', '两次验收图均不能提供可靠盒边位姿，无法确认离面'
    if '稳定持物区间' in e: return '闭爪持物区间不通过', '未解决', '目标500，五次回读均492；不在配置持物区间480～485内'
    if '需要回抬' in e: return '细接近要求回抬', '未解决', '高度或对齐条件触发回抬分支，程序结束细接近；需结合视觉记录判定触发是否合理'
    return '待分类', '待核查', e

def main():
    runs = {}
    for f in SOURCE.glob('*.json'):
        try: d = json.loads(f.read_text(encoding='utf-8-sig'))
        except (ValueError, OSError): continue
        if d.get('type') != 'autonomous_grasp_result': continue
        t = dt.datetime.fromisoformat(d['started_at']).astimezone(TZ)
        if t.date().isoformat() == DAY:
            runs[d['run_id']] = (f, d, t)
    rows = []
    dest = HERE / 'evidence' / 'pc_results'
    dest.mkdir(parents=True, exist_ok=True)
    for n, (f, d, t) in enumerate(sorted(runs.values(), key=lambda x: x[2]), 1):
        category, resolution, detail = classify(d)
        log_path = SOURCE/(d['run_id']+'.log')
        log = log_path.read_text(encoding='utf-8', errors='replace') if log_path.exists() else ''
        outcome, evidence = grasp_outcome(d, log)
        e = d.get('error') or ''
        stage = re.search(r'本轮结束于([^；]+)', e)
        end = dt.datetime.fromisoformat(d['completed_at']).astimezone(TZ)
        row = dict(序号=n, 开始时间=t.strftime('%H:%M:%S'), 结束时间=end.strftime('%H:%M:%S'),
                   耗时秒=round((end-t).total_seconds(), 2), run_id=d['run_id'], request_id=d['request_id'],
                   结果=outcome, 程序原始结果=d['status'], 抓取证据=evidence,
                   失败阶段=stage.group(1) if stage else '主控入口/中断',
                   原因分类=category, 处理状态=resolution, 原因说明=detail, 原始错误=e, 结果文件=f.name)
        rows.append(row)
        for src in (f, SOURCE/(d['run_id']+'.log'), SOURCE/(d['run_id']+'_pipeline.json')):
            if src.exists(): shutil.copy2(src, dest/src.name)
        for name in set(re.findall(r'grasp_trial_\d{8}_\d{6}_[a-z0-9]+\.json', log)):
            src = ROOT/'k210_camera'/'vision_grasp_results'/name
            if src.exists(): shutil.copy2(src, dest/name)
    with (HERE/'逐轮尝试_20261129.csv').open('w', encoding='utf-8-sig', newline='') as out:
        w=csv.DictWriter(out, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    counts = collections.Counter(r['原因分类'] for r in rows if r['结果']=='失败')
    all_errors = collections.Counter(r['原因分类'] for r in rows)
    outcomes = collections.Counter(r['结果'] for r in rows)
    failures = outcomes['失败']
    stats = dict(日期=DAY, 时区='Asia/Shanghai', 统计口径='夹到即成功，后续验收或试提异常不扣除成功',
                 总尝试=len(rows), 成功=outcomes['成功'], 失败=failures,
                 待现场确认=outcomes['待现场确认'], 中断=outcomes['中断'],
                 成功占全部尝试=outcomes['成功']/len(rows), 失败分类=dict(counts), 程序报错分类=dict(all_errors))
    (HERE/'统计摘要_20261129.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = ['# 2026年11月29日抓取尝试统计与通信排查', '',
        '## 统计口径', '',
        '**本版按用户要求：只要夹到药盒就算成功，之后的视觉验收、试提验收不通过不影响本次抓取成功。这里修改的是统计报告，不修改机器人运行时的判断逻辑和返回值。**', '',
        f"北京时间，按 started_at 归日、run_id 去重。共{len(rows)}次独立运行：**成功{outcomes['成功']}次，失败{failures}次，待现场确认{outcomes['待现场确认']}次，中断{outcomes['中断']}次**。时间范围为"+rows[0]['开始时间']+'至'+rows[-1]['结束时间']+'。', '',
        f"成功占全部尝试 **{outcomes['成功']/len(rows):.2%}**。仅在已判定的成功与失败中计算，为{outcomes['成功']}/{outcomes['成功']+failures}，即 **{outcomes['成功']/(outcomes['成功']+failures):.2%}**。待确认和中断独立列示，不混算失败。", '',
        '以本地 controller_results 的结构化最终结果为主，与同编号日志、pipeline互相核对。未发现今天有pipeline但无最终结果、或有日志但无最终结果的遗漏。一次运行中的补拍、候选尝试和串口重试不重复计为新一轮。手工curl、独立preview、未保存的终端实验不能据此保证已全量覆盖。', '',
        '判定依据：有“闭爪后夹爪及臂姿反馈稳定”记录的5轮，按本次宽口径记抓取成功，包括3轮试提视觉验收失败及2轮闭爪后试提通信失败；另第27轮由用户现场确认实际夹住，计成功，共6轮。日志持物反馈用作本次统计代理，不宣称照片独立证实药盒离面。每轮只计一个抓取结果，原始程序failed和后续异常另列保留。', '',
        '## 抓取结果分布', '',
        '|结果|次数|占全部38次尝试|', '|---|---:|---:|',
        *[f'|{k}|{outcomes[k]}|{outcomes[k]/len(rows):.2%}|' for k in ['成功','失败','待现场确认','中断']], '',
        '## 失败原因占比', '',
        '本表只统计尚未记录到夹取成功的失败轮次；夹到之后发生的异常不计入失败分母。', '',
        f'| 原因 | 次数 | 占{failures}次失败 | 占{len(rows)}次尝试 | 当前处理状态 |',
        '|---|---:|---:|---:|---|']
    for category, count in counts.most_common():
        resolution=next(r['处理状态'] for r in rows if r['原因分类']==category)
        ratio=f'{count/failures:.2%}'
        lines.append(f'| {category} | {count} | {ratio} | {count/len(rows):.2%} | {resolution} |')
    lines += ['', '## 已解决、已调整与未解决的区分', '',
        '- HTTP入口：开始两次连接被拒绝，后续已进入拍照及运动，说明连接恢复。没有足够证据确定当时是服务未启动、转发未就绪还是其他端点问题，因此只标“恢复”，不标根因已解决。',
        '- 5号舵机到位超时：两次末次偏差分别+13、+11，其他关节均在±10内。后续任务已包含5号±15配置；这一判断门槛已调整，但尚不能证明真实定位误差消除，也没有同姿态复测通过的证据。',
        '- 运动后串口通信失败：程序报错共20次，其中18次阻断夹取，另2次发生在闭爪持物记录之后，按新口径已计抓取成功。通信故障本身仍未解决。末轮日志证明两轮延长接收及一次重发查询已执行，最终仍零字节。',
        '- 试提视觉验收失败3次：按新口径全部计抓取成功，不再列入抓取失败；验收算法本身没有因此修复，只是本次统计不再要求其通过。',
        '- 第27轮持物区间不通过：用户已现场确认实际夹住，已计抓取成功。注明目标500、五次回读均492、配置区间480～485；程序因此报错，区间不匹配问题本身未修改。',
        '- 其余视觉、规划和细接近回抬问题：均无充分证据标为根因已解决。后续偶尔通过同一阶段，只能证明并非每轮必发。',
        '- 因此，本次统计没有能严格标为“根因已解决且经针对性实机验证”的类别。', '',
        '## 每一轮记录', '',
        '表内时间为开始时间；编号前8位用于浏览，完整run_id、request_id、结束时间、耗时和原始错误见同目录CSV。每条记录对应 evidence/pc_results 中同编号日志和结果。', '',
        '|序号|开始时间|run_id前8位|抓取结果|原始报错/原因|问题处理状态|', '|---:|---|---|---|---|---|']
    for r in rows:
        lines.append(f"|{r['序号']}|{r['开始时间']}|{r['run_id'][:8]}|{r['结果']}|{r['原因分类']}：{r['原因说明']}|{r['处理状态']}|")
    lines += ['', '## 计为成功的6轮', '',
        '|序号|开始时间|run_id前8位|抓取结果|依据|', '|---:|---|---|---|---|']
    for r in rows:
        if r['结果'] in ['成功', '待现场确认']:
            lines.append(f"|{r['序号']}|{r['开始时间']}|{r['run_id'][:8]}|{r['结果']}|{r['抓取证据']}|")
    lines += ['', '## 最新一轮通信失败的底层证据', '',
        '本轮run_id：9747b8c2051241438233747f945195a4；task_id：e640364be2a249fd857095341661bab9。失败阶段 verify_same_box_grasp.py，下发3～6号关节目标132、347、625、457。', '',
        '|树莓派日志时间|事件|', '|---|---|',
        '|16:59:36.349|MOVE帧写入并flush返回，HTTP返回202；这不代表控制板确认执行|',
        '|约16:59:36.850|等待0.5秒后，位置查询帧写入完成|',
        '|16:59:37.850|第一次延长接收等待|',
        '|16:59:38.850|第二次延长接收等待|',
        '|16:59:40.050|重新发送一次位置查询|',
        '|16:59:41.053|查询超时：rx_bytes=0，decoded_frames=0，receive_retries=2，stage=requery_receive|',
        '|17:00:17.724|HTTP仍响应新的move请求，返回409；说明此前通信失败没有立即杀死HTTP服务|', '',
        '直接结论：运动前查询连续正常，约102ms收到22字节；这条运动后第一次查询及重查询均未收到字节。这不是收到关节位置后因误差超限而失败，也不是JPEG解码问题。现有证据不能区分控制板没有发送、链路丢失或底层接收异常；写入成功也不能证明STM32已经正确接收。', '',
        '本轮查询耗时4.203秒，加上动作后0.5秒等待，与主控记录4.705秒一致。其他19次归为同类是依据主控报错；没有底层日志的轮次不能直接宣称全部都是零字节。', '',
        'SSH检查：用户级grasp-arm.service今天无记录、当前未运行；系统级同名服务不存在。历史journal能查到11月26日；今天后几轮在终端通过tee保存到了logs，因此查同名unit仍No entries。USB内核记录未见今天相关掉线/重置，get_throttled=0x0；这不能排除机械臂板端供电或串口信号问题。读取完时服务进程已不在，何时及为何退出缺少明确退出记录，不能把这一当前状态倒推为运动失败原因。', '',
        '主控与Pi日志时间有小于1秒的偏差，按task_id和目标关联，不以毫秒时间完全相等为前提。原始服务日志已复制为 evidence/arm_20261129_165738.log。', '',
        '## 下一步优先级', '',
        '1. 优先排查运动后零回复。继续保留serial_trace，核查控制板运动/接收/查询处理与板端供电、串口信号；不要用放宽关节容差代替通信排查。',
        '2. 试提视觉验收问题单独保留为后续改善项；按本次口径不扣除已夹到的成功，不作为本次抓取失败优先项。',
        '3. 核查标定板空间支持失败的图像和板配置。能解码12～15个标记，不等于有可靠板位姿。',
        '4. 对两轮回抬分支核对实际TCP与视觉误差，确认触发是否合理，再决定是否修改。',
        '5. 单独复测5号±15容差后的到位结果；第27轮已由现场确认夹住，492与480～485区间不一致留作配置核对项，不扣除本轮成功。', '',
        '本次仅统计、保存证据并SSH只读检查；没有修改运动逻辑，没有启动/重启服务，没有下发运动，没有提交或推送Git。', '']
    (HERE/'今日尝试统计_20261129.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps(stats, ensure_ascii=False, indent=2))

if __name__ == '__main__': main()
