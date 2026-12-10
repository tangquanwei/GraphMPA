/**
 * GraphMPA Interactive 3-Act Animated Stage (PubMedQA Edition)
 *
 * Pure vanilla SVG + requestAnimationFrame timeline engine with deterministic seek(t)
 * for both interactive web playback (EN / ZH) and headless frame-by-frame GIF export.
 *
 * Timeline (36.0 seconds total):
 *   Act 1 [00.0s - 12.0s] : Document -> Hierarchical Leiden Graph Index
 *   Act 2 [12.0s - 24.0s] : User Question -> Cross-Layer Retrieval -> Reasoned Answer
 *   Act 3 [24.0s - 36.0s] : Mode-Seeking Preference Alignment (MSPA) Training & Ablation
 */
(function (global) {
  'use strict';

  const TOTAL_DURATION = 36.0;
  const ACTS = [
    { id: 1, start: 0.0, end: 12.0 },
    { id: 2, start: 12.0, end: 24.0 },
    { id: 3, start: 24.0, end: 36.0 },
  ];

  const COPY = {
    en: {
      act1_tab: '1. Document → Index',
      act2_tab: '2. Query → Answer',
      act3_tab: '3. MSPA Training',
      play: 'Play',
      pause: 'Pause',
      replay: 'Replay',
      hover_hint: 'Hover any node to inspect passage',
      // Act 1
      a1_head: 'ACT 1 · Building the Hierarchical Graph Index',
      a1_sub_split: 'Step 1/4: Split PubMedQA clinical abstracts into fine-grained chunks D₁–D₆',
      a1_sub_sim: 'Step 2/4: Encode with BGE-M3 & prune weak edges below τ = 0.50 (Zero GPT-4 entity extraction)',
      a1_sub_leiden: 'Step 3/4: Leiden algorithm clusters semantically related passages into tight communities',
      a1_sub_sum: 'Step 4/4: Summarize each community into Layer-1 abstract nodes → 2-Layer FAISS Index ready',
      a1_doc_title: 'PubMedQA Abstracts',
      a1_doc_line1: 'Study A: Placental cases',
      a1_doc_line2: 'WBC (p=.018), antibiotics',
      a1_doc_line3: 'Clinical link (p=0.019)',
      a1_doc_line4: 'Study B: Spina bifida',
      a1_doc_line5: 'Prior VO2peak doubts',
      a1_doc_line6: 'VO2peak confirms VO2max',
      a1_layer0: 'LAYER 0 · Fine-Grained Chunks (FAISS)',
      a1_layer1: 'LAYER 1 · Community Summaries (FAISS)',
      a1_badge_nofour: 'Entity-Free · No GPT-4',
      a1_comm_a: 'Community A · Chorioamnionitis',
      a1_comm_b: 'Community B · Spina Bifida',
      a1_s1_lbl: 'S₁: Chorioamnionitis Summary',
      a1_s2_lbl: 'S₂: Spina Bifida VO2 Summary',
      a1_llm_chip: 'LLM Summarizer',
      a1_ready: '2-Layer FAISS Index Ready',
      // Act 2
      a2_head: 'ACT 2 · From User Question to Grounded Answer',
      a2_sub_enc: 'Step 1/3: Encode user question with BGE-M3 and scan both Layer 1 & Layer 0 simultaneously',
      a2_sub_ret: 'Step 2/3: Rank candidates across all layers by descending cosine similarity (Top-K)',
      a2_sub_gen: 'Step 3/3: Feed mixed Layer-1 summary + Layer-0 evidence into LLM → decisive reasoned answer',
      a2_query_lbl: 'USER QUESTION',
      a2_query_text: 'Does histologic chorioamnionitis correspond to clinical infection?',
      a2_topk_title: 'CROSS-LAYER TOP-K RANKING',
      a2_hit1: 'S₁ · Histologic correlates with maternal infection',
      a2_hit2: 'D₂ · Antibiotic usage (p=0.0095) & higher WBC',
      a2_hit3: 'D₃ · Clinical indicators significant (p=0.019)',
      a2_ans_title: 'GRAPHMPA OUTPUT',
      a2_reason1: '###Reason: Summary S₁ + clinical findings',
      a2_reason2: '(p=0.0095, p=0.018) confirm strong correlation.',
      a2_answer: '###Answer: yes ✓',
      a2_cmp: 'Flat RAG (L0) hedges "maybe" · GraphMPA commits "yes" ✓',
      // Act 3
      a3_head: 'ACT 3 · Mode-Seeking Preference Alignment (MSPA)',
      a3_sub_data: 'Step 1/3: Auto-synthesize progressive contexts C₁⊂C₂⊂C₃ with reasoned chosen vs bare rejected',
      a3_sub_kl: 'Step 2/3: Minimize Reverse-KL (exo_pair) so policy locks onto the optimal mode instead of hedging',
      a3_sub_lora: 'Step 3/3: Attach 4-bit MSPA LoRA adapter → strict monotonic ablation gain verified on Colab T4',
      a3_prog_title: 'PROGRESSIVE CONTEXTS (D_pref)',
      a3_chosen_t: 'Chosen y_w (Preferred ✓)',
      a3_chosen_b: '###Reason: Elevated WBC & p=0.019...\n###Answer: yes',
      a3_rej_t: 'Rejected y_l (No Reasoning ✗)',
      a3_rej_b: 'yes',
      a3_dist_title: 'REVERSE-KL vs FORWARD-KL',
      a3_target_leg: 'Target p*',
      a3_dpo_leg: 'DPO (Mean-Seeking)',
      a3_ms_leg: 'MSPA (Mode-Seeking)',
      a3_step_lbl: 'Training Step',
      a3_abl_title: 'COLAB T4 ABLATION (PUBMEDQA · QWEN3-4B)',
      a3_lora_badge: 'MSPA LoRA Attached ✓',
      // Node tooltips
      nodes: {
        D1: 'D₁ (Study A): Retrospective review of 52 histologic chorioamnionitis cases vs 52 controls.',
        D2: 'D₂ (Study A): Associated with maternal antibiotic usage (p=0.0095) and higher WBC (p=0.018).',
        D3: 'D₃ (Study A): ≥1 clinical indicator significantly associated with histologic findings (p=0.019).',
        D4: 'D₄ (Study B): 20 ambulatory children with spina bifida underwent treadmill testing.',
        D5: 'D₅ (Study B): Prior studies questioned whether treadmill VO2peak reflects true VO2max.',
        D6: 'D₆ (Study B): Study confirms incremental treadmill VO2peak validly indicates VO2max.',
        S1: 'S₁ (Layer 1 Summary): Histologic chorioamnionitis reliably correlates with clinical maternal infection indicators.',
        S2: 'S₂ (Layer 1 Summary): Incremental treadmill VO2peak is a valid measure of maximal oxygen uptake in spina bifida.',
      },
    },
    zh: {
      act1_tab: '1. 文档 → 层次索引',
      act2_tab: '2. 问题 → 推理答案',
      act3_tab: '3. MSPA 模型训练',
      play: '播放',
      pause: '暂停',
      replay: '重播',
      hover_hint: '悬停任意节点可查看对应原文',
      // Act 1
      a1_head: '第一幕 · 文档如何构建为两层图索引',
      a1_sub_split: '步骤 1/4：将 PubMedQA 医学文献切分为细粒度片段节点 D₁–D₆',
      a1_sub_sim: '步骤 2/4：用 BGE-M3 编码并过滤低于阈值 τ = 0.50 的弱边（无需 GPT-4 抽实体）',
      a1_sub_leiden: '步骤 3/4：Leiden 社区发现算法自动将语义紧密的片段聚拢为紧凑社区',
      a1_sub_sum: '步骤 4/4：为每个社区生成 Layer-1 高层摘要节点 → 两层 FAISS 索引构建完成',
      a1_doc_title: 'PubMedQA 临床文献',
      a1_doc_line1: '研究A：胎盘绒毛膜羊膜炎',
      a1_doc_line2: '白细胞与抗生素显著相关',
      a1_doc_line3: '临床感染指标 (p=0.019)',
      a1_doc_line4: '研究B：脊柱裂跑步机测试',
      a1_doc_line5: '早期对 VO2peak 的质疑',
      a1_doc_line6: '证实可反映 VO2max',
      a1_layer0: 'LAYER 0 · 细粒度原文片段（FAISS）',
      a1_layer1: 'LAYER 1 · 社区高层摘要（FAISS）',
      a1_badge_nofour: '免实体构图 · 零 GPT-4',
      a1_comm_a: '社区 A · 绒毛膜羊膜炎研究',
      a1_comm_b: '社区 B · 脊柱裂运动测试',
      a1_s1_lbl: 'S₁：绒毛膜羊膜炎全局摘要',
      a1_s2_lbl: 'S₂：脊柱裂 VO2 全局摘要',
      a1_llm_chip: 'LLM 摘要器',
      a1_ready: '两层 FAISS 索引就绪',
      // Act 2
      a2_head: '第二幕 · 用户问题如何一步步变成答案',
      a2_sub_enc: '步骤 1/3：用 BGE-M3 编码问题，同时向 Layer 1 与 Layer 0 发射语义检索波',
      a2_sub_ret: '步骤 2/3：合并全部层级候选并按余弦相似度降序重排，选出跨层 Top-K 证据',
      a2_sub_gen: '步骤 3/3：融合高层摘要 S₁ 与底层细节 D₂/D₃ 输入模型 → 输出结构化推理与果断答案',
      a2_query_lbl: '用户问题 (Query)',
      a2_query_text: '组织学绒毛膜羊膜炎是否与母体临床感染指标相关？',
      a2_topk_title: '跨层联合 TOP-K 重排结果',
      a2_hit1: 'S₁ · 组织学表现与母体临床感染显著相关',
      a2_hit2: 'D₂ · 抗生素使用 (p=0.0095) 与白细胞升高',
      a2_hit3: 'D₃ · 至少 1 项临床指标显著相关 (p=0.019)',
      a2_ans_title: 'GRAPHMPA 生成输出',
      a2_reason1: '###Reason: 高层摘要 S₁ 与临床数据',
      a2_reason2: '（p=0.0095, p=0.018）一致证实二者高度相关。',
      a2_answer: '###Answer: yes ✓',
      a2_cmp: '传统 RAG（仅 L0）常答 "maybe" · GraphMPA 果断输出 "yes" ✓',
      // Act 3
      a3_head: '第三幕 · 模型如何通过 MSPA 寻峰训练对齐',
      a3_sub_data: '步骤 1/3：按渐进式上下文 C₁⊂C₂⊂C₃ 自动构造「带推理正样本 vs 裸答案负样本」',
      a3_sub_kl: '步骤 2/3：最小化逆 KL（exo_pair）使策略曲线收窄锁死在最优主峰，避免均值妥协',
      a3_sub_lora: '步骤 3/3：挂载 4-bit MSPA LoRA 权重 → Colab T4 实测消融严格递增',
      a3_prog_title: '渐进式上下文偏好数据 (D_pref)',
      a3_chosen_t: '正样本 y_w（带推理 ✓）',
      a3_chosen_b: '###Reason: 白细胞升高且 p=0.019...\n###Answer: yes',
      a3_rej_t: '负样本 y_l（无推理裸答 ✗）',
      a3_rej_b: 'yes',
      a3_dist_title: '逆 KL vs 前向 KL 演化',
      a3_target_leg: '目标分布 p*',
      a3_dpo_leg: 'DPO（均值覆盖）',
      a3_ms_leg: 'MSPA（精准寻峰）',
      a3_step_lbl: '训练步数 Step',
      a3_abl_title: 'COLAB T4 消融实测（PUBMEDQA · 4B）',
      a3_lora_badge: 'MSPA LoRA 已挂载 ✓',
      nodes: {
        D1: 'D₁（研究 A）：回顾性分析 52 例组织学绒毛膜羊膜炎与 52 例对照组胎盘样本。',
        D2: 'D₂（研究 A）：与母体抗生素使用（p=0.0095）及更高白细胞计数（p=0.018）显著相关。',
        D3: 'D₃（研究 A）：出现 ≥1 项临床感染指标与组织学诊断显著相关（p=0.019）。',
        D4: 'D₄（研究 B）：20 名可独立行走的脊柱裂儿童参与了递增负荷跑步机测试。',
        D5: 'D₅（研究 B）：早期研究质疑跑步机测得的 VO2peak 能否反映真实最大摄氧量。',
        D6: 'D₆（研究 B）：结果表明跑步机 VO2peak 是评估脊柱裂儿童 VO2max 的有效指标。',
        S1: 'S₁（Layer 1 社区摘要）：组织学绒毛膜羊膜炎与母体临床感染指标呈显著正相关。',
        S2: 'S₂（Layer 1 社区摘要）：递增跑步机测试的 VO2peak 可有效表征脊柱裂儿童最大摄氧量。',
      },
    },
  };

  function clamp01(v) {
    return v < 0 ? 0 : v > 1 ? 1 : v;
  }
  function easeOutCubic(v) {
    const t = clamp01(v);
    return 1 - Math.pow(1 - t, 3);
  }
  function easeInOutCubic(v) {
    const t = clamp01(v);
    return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  }
  function lerp(a, b, t) {
    return a + (b - a) * clamp01(t);
  }
  function seg(t, t0, t1) {
    return clamp01((t - t0) / (t1 - t0));
  }

  function svgEl(tag, attrs, text) {
    const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
    if (attrs) {
      for (const k in attrs) el.setAttribute(k, String(attrs[k]));
    }
    if (text !== undefined) el.textContent = text;
    return el;
  }

  function buildCurvePath(fn, xStart, xEnd, yBase, height, steps) {
    let d = '';
    for (let i = 0; i <= steps; i++) {
      const u = i / steps;
      const x = xStart + u * (xEnd - xStart);
      const val = fn(-4 + u * 8);
      const y = yBase - val * height;
      d += (i === 0 ? 'M' : 'L') + x.toFixed(1) + ',' + y.toFixed(1) + ' ';
    }
    return d;
  }

  function buildAreaPath(fn, xStart, xEnd, yBase, height, steps) {
    const line = buildCurvePath(fn, xStart, xEnd, yBase, height, steps);
    return `${line} L${xEnd.toFixed(1)},${yBase.toFixed(1)} L${xStart.toFixed(1)},${yBase.toFixed(1)} Z`;
  }

  function mount(container, options) {
    const opts = Object.assign(
      { lang: 'en', autoplay: true, showControls: true, loop: true },
      options || {}
    );

    let lang = opts.lang === 'zh' ? 'zh' : 'en';
    let playing = !!opts.autoplay;
    let speed = 1.0;
    let currentTime = 0.0;
    let lastTs = null;
    let rafId = null;

    container.innerHTML = '';
    container.style.position = 'relative';

    // Build wrapper UI
    const root = document.createElement('div');
    root.className = 'gmpa-stage-root';
    root.style.cssText =
      'background:#ffffff;border:1px solid #e2e8f0;border-radius:16px;overflow:hidden;box-shadow:0 12px 32px -16px rgba(15,23,42,0.12);';

    // Top Act Switcher Bar
    let topBar = null;
    const actButtons = [];
    if (opts.showControls) {
      topBar = document.createElement('div');
      topBar.style.cssText =
        'display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;padding:12px 16px;background:#f8fafc;border-bottom:1px solid #e2e8f0;';
      const tabsWrap = document.createElement('div');
      tabsWrap.style.cssText = 'display:flex;flex-wrap:wrap;gap:6px;';
      ACTS.forEach((act, idx) => {
        const b = document.createElement('button');
        b.type = 'button';
        b.style.cssText =
          'padding:6px 14px;border-radius:9999px;font-size:13px;font-weight:600;border:1px solid #cbd5e1;cursor:pointer;transition:all .2s;';
        b.addEventListener('click', () => {
          currentTime = act.start + 0.05;
          render(currentTime);
        });
        actButtons.push(b);
        tabsWrap.appendChild(b);
      });
      const hint = document.createElement('span');
      hint.className = 'gmpa-hover-hint';
      hint.style.cssText = 'font-size:12px;color:#64748b;';
      topBar.appendChild(tabsWrap);
      topBar.appendChild(hint);
      root.appendChild(topBar);
    }

    // SVG Canvas (960 x 520 viewBox)
    const stageWrap = document.createElement('div');
    stageWrap.style.cssText = 'position:relative;width:100%;background:#f8f6f2;';

    const svg = svgEl('svg', {
      viewBox: '0 0 960 520',
      width: '100%',
      style: 'display:block;height:auto;user-select:none;',
    });

    // Defs: gradients, dot pattern, arrow markers, glow filter
    const defs = svgEl('defs');
    const dotPat = svgEl('pattern', {
      id: 'gmpa-dots',
      width: '22',
      height: '22',
      patternUnits: 'userSpaceOnUse',
    });
    dotPat.appendChild(svgEl('circle', { cx: '2', cy: '2', r: '1.1', fill: 'rgba(15,23,42,0.08)' }));
    defs.appendChild(dotPat);

    const bgGrad = svgEl('radialGradient', { id: 'gmpa-glow', cx: '85%', cy: '15%', r: '60%' });
    bgGrad.appendChild(svgEl('stop', { offset: '0%', 'stop-color': '#0d9488', 'stop-opacity': '0.12' }));
    bgGrad.appendChild(svgEl('stop', { offset: '100%', 'stop-color': '#f8f6f2', 'stop-opacity': '0' }));
    defs.appendChild(bgGrad);

    const arrowTeal = svgEl('marker', {
      id: 'arrow-teal',
      viewBox: '0 0 10 10',
      refX: '8',
      refY: '5',
      markerWidth: '6',
      markerHeight: '6',
      orient: 'auto-start-reverse',
    });
    arrowTeal.appendChild(svgEl('path', { d: 'M 0 1 L 10 5 L 0 9 z', fill: '#0d9488' }));
    defs.appendChild(arrowTeal);

    const arrowAmber = svgEl('marker', {
      id: 'arrow-amber',
      viewBox: '0 0 10 10',
      refX: '8',
      refY: '5',
      markerWidth: '6',
      markerHeight: '6',
      orient: 'auto-start-reverse',
    });
    arrowAmber.appendChild(svgEl('path', { d: 'M 0 1 L 10 5 L 0 9 z', fill: '#f59e0b' }));
    defs.appendChild(arrowAmber);

    svg.appendChild(defs);

    // Background layer
    svg.appendChild(svgEl('rect', { x: 0, y: 0, width: 960, height: 520, fill: '#f8f6f2' }));
    svg.appendChild(svgEl('rect', { x: 0, y: 0, width: 960, height: 520, fill: 'url(#gmpa-dots)' }));
    svg.appendChild(svgEl('rect', { x: 0, y: 0, width: 960, height: 520, fill: 'url(#gmpa-glow)' }));

    // Top Header Banner inside SVG (so GIF captures title & live step caption!)
    const headerGroup = svgEl('g');
    headerGroup.appendChild(
      svgEl('rect', { x: 24, y: 16, width: 912, height: 64, rx: 14, fill: 'rgba(255,255,255,0.92)', stroke: '#e2e8f0', 'stroke-width': 1.2 })
    );
    const actPillRect = svgEl('rect', { x: 38, y: 28, width: 88, height: 22, rx: 11, fill: '#0d9488' });
    const actPillTxt = svgEl('text', {
      x: 82,
      y: 43,
      'text-anchor': 'middle',
      fill: '#ffffff',
      'font-size': '11',
      'font-weight': '700',
      'font-family': 'Plus Jakarta Sans, Noto Sans SC, sans-serif',
    });
    const headTitle = svgEl('text', {
      x: 138,
      y: 44,
      fill: '#0f172a',
      'font-size': '16',
      'font-weight': '800',
      'font-family': 'Plus Jakarta Sans, Noto Sans SC, sans-serif',
    });
    const headSub = svgEl('text', {
      x: 38,
      y: 69,
      fill: '#475569',
      'font-size': '12.5',
      'font-weight': '500',
      'font-family': 'Inter, Noto Sans SC, sans-serif',
    });
    // Minimal progress indicator bar inside SVG bottom edge (great for GIF)
    const svgProgBg = svgEl('rect', { x: 24, y: 504, width: 912, height: 5, rx: 2.5, fill: '#e2e8f0' });
    const svgProgFill = svgEl('rect', { x: 24, y: 504, width: 0, height: 5, rx: 2.5, fill: '#0d9488' });

    headerGroup.appendChild(actPillRect);
    headerGroup.appendChild(actPillTxt);
    headerGroup.appendChild(headTitle);
    headerGroup.appendChild(headSub);
    svg.appendChild(headerGroup);

    // Dynamic Scene Container
    const sceneLayer = svgEl('g');
    svg.appendChild(sceneLayer);
    svg.appendChild(svgProgBg);
    svg.appendChild(svgProgFill);

    // Interactive Tooltip Overlay
    const tooltip = document.createElement('div');
    tooltip.style.cssText =
      'position:absolute;pointer-events:none;display:none;max-width:300px;padding:10px 12px;border-radius:10px;background:rgba(15,23,42,0.95);color:#f8fafc;font-size:12px;line-height:1.5;box-shadow:0 10px 25px rgba(15,23,42,0.25);z-index:20;border:1px solid rgba(45,212,191,0.35);';
    stageWrap.appendChild(svg);
    stageWrap.appendChild(tooltip);
    root.appendChild(stageWrap);

    function attachTooltip(el, nodeKey) {
      if (!opts.showControls) return;
      el.style.cursor = 'pointer';
      el.addEventListener('mouseenter', (ev) => {
        tooltip.textContent = COPY[lang].nodes[nodeKey] || '';
        tooltip.style.display = 'block';
        moveTooltip(ev);
      });
      el.addEventListener('mousemove', moveTooltip);
      el.addEventListener('mouseleave', () => {
        tooltip.style.display = 'none';
      });
    }
    function moveTooltip(ev) {
      const rect = stageWrap.getBoundingClientRect();
      let x = ev.clientX - rect.left + 14;
      let y = ev.clientY - rect.top - 12;
      if (x + 310 > rect.width) x = ev.clientX - rect.left - 310;
      if (y < 8) y = 8;
      tooltip.style.left = x + 'px';
      tooltip.style.top = y + 'px';
    }

    // Bottom Video Controls
    let playBtn, replayBtn, speedBtn, slider, timeLabel;
    if (opts.showControls) {
      const bar = document.createElement('div');
      bar.style.cssText =
        'display:flex;align-items:center;gap:12px;padding:10px 16px;background:#0f172a;color:#e2e8f0;font-size:13px;';
      playBtn = document.createElement('button');
      playBtn.type = 'button';
      playBtn.style.cssText =
        'padding:5px 14px;border-radius:9999px;background:#0d9488;color:#fff;font-weight:700;border:none;cursor:pointer;min-width:74px;';
      playBtn.addEventListener('click', () => {
        playing = !playing;
        lastTs = null;
        updateChrome();
      });

      replayBtn = document.createElement('button');
      replayBtn.type = 'button';
      replayBtn.style.cssText =
        'padding:5px 10px;border-radius:9999px;background:#1e293b;color:#cbd5e1;font-weight:600;border:1px solid #334155;cursor:pointer;';
      replayBtn.addEventListener('click', () => {
        currentTime = 0;
        playing = true;
        lastTs = null;
        render(currentTime);
      });

      slider = document.createElement('input');
      slider.type = 'range';
      slider.min = '0';
      slider.max = String(TOTAL_DURATION);
      slider.step = '0.05';
      slider.value = '0';
      slider.style.cssText = 'flex:1;accent-color:#14b8a6;cursor:pointer;';
      slider.addEventListener('input', () => {
        currentTime = parseFloat(slider.value);
        render(currentTime);
      });

      timeLabel = document.createElement('span');
      timeLabel.style.cssText = 'font-family:JetBrains Mono,monospace;font-size:12px;color:#94a3b8;min-width:78px;text-align:right;';

      speedBtn = document.createElement('button');
      speedBtn.type = 'button';
      speedBtn.textContent = '1.0×';
      speedBtn.style.cssText =
        'padding:4px 9px;border-radius:9999px;background:#1e293b;color:#cbd5e1;font-family:JetBrains Mono,monospace;font-size:12px;border:1px solid #334155;cursor:pointer;';
      const speeds = [0.75, 1.0, 1.5];
      speedBtn.addEventListener('click', () => {
        const nextIdx = (speeds.indexOf(speed) + 1) % speeds.length;
        speed = speeds[nextIdx];
        speedBtn.textContent = speed.toFixed(speed === 1.0 ? 1 : 2).replace(/0$/, '') + '×';
      });

      bar.appendChild(playBtn);
      bar.appendChild(replayBtn);
      bar.appendChild(slider);
      bar.appendChild(timeLabel);
      bar.appendChild(speedBtn);
      root.appendChild(bar);
    }

    container.appendChild(root);

    function formatTime(sec) {
      const s = Math.floor(sec);
      return '00:' + (s < 10 ? '0' + s : '' + s);
    }

    function updateChrome() {
      const c = COPY[lang];
      const actIdx = currentTime < 12 ? 0 : currentTime < 24 ? 1 : 2;
      if (opts.showControls) {
        const labels = [c.act1_tab, c.act2_tab, c.act3_tab];
        actButtons.forEach((b, i) => {
          b.textContent = labels[i];
          if (i === actIdx) {
            b.style.background = '#0d9488';
            b.style.borderColor = '#0d9488';
            b.style.color = '#ffffff';
          } else {
            b.style.background = '#ffffff';
            b.style.borderColor = '#cbd5e1';
            b.style.color = '#475569';
          }
        });
        const hintEl = topBar.querySelector('.gmpa-hover-hint');
        if (hintEl) hintEl.textContent = c.hover_hint;
        playBtn.textContent = playing ? '⏸ ' + c.pause : '▶ ' + c.play;
        replayBtn.textContent = '↺ ' + c.replay;
        slider.value = currentTime.toFixed(2);
        timeLabel.textContent = `${formatTime(currentTime)} / ${formatTime(TOTAL_DURATION)}`;
      }
      svgProgFill.setAttribute('width', (912 * clamp01(currentTime / TOTAL_DURATION)).toFixed(1));
    }

    // ---------- ACT 1 RENDERER (0s - 12s) ----------
    function renderAct1(lt) {
      const c = COPY[lang];
      actPillTxt.textContent = 'ACT 1 / 3';
      headTitle.textContent = c.a1_head;
      if (lt < 2.6) headSub.textContent = c.a1_sub_split;
      else if (lt < 5.8) headSub.textContent = c.a1_sub_sim;
      else if (lt < 8.8) headSub.textContent = c.a1_sub_leiden;
      else headSub.textContent = c.a1_sub_sum;

      // Left Source Document Card
      const docOp = 1 - 0.35 * seg(lt, 2.5, 4.0);
      const docG = svgEl('g', { opacity: docOp.toFixed(2) });
      docG.appendChild(svgEl('rect', { x: 28, y: 112, width: 204, height: 356, rx: 14, fill: '#ffffff', stroke: '#cbd5e1', 'stroke-width': 1.4 }));
      docG.appendChild(svgEl('rect', { x: 28, y: 112, width: 204, height: 38, rx: 14, fill: '#0f172a' }));
      docG.appendChild(svgEl('rect', { x: 28, y: 136, width: 204, height: 14, fill: '#0f172a' }));
      docG.appendChild(svgEl('text', { x: 44, y: 136, fill: '#ffffff', 'font-size': '12.5', 'font-weight': '700' }, c.a1_doc_title));

      // Mini chunk boxes inside source doc
      const docSlices = [
        { y: 164, color: '#ccfbf1', border: '#0d9488', txt: 'D₁ · ' + c.a1_doc_line1 },
        { y: 214, color: '#ccfbf1', border: '#0d9488', txt: 'D₂ · ' + c.a1_doc_line2 },
        { y: 264, color: '#ccfbf1', border: '#0d9488', txt: 'D₃ · ' + c.a1_doc_line3 },
        { y: 318, color: '#fef3c7', border: '#f59e0b', txt: 'D₄ · ' + c.a1_doc_line4 },
        { y: 368, color: '#fef3c7', border: '#f59e0b', txt: 'D₅ · ' + c.a1_doc_line5 },
        { y: 418, color: '#fef3c7', border: '#f59e0b', txt: 'D₆ · ' + c.a1_doc_line6 },
      ];
      docSlices.forEach((s, i) => {
        const hl = easeOutCubic(seg(lt, i * 0.25, i * 0.25 + 0.5));
        docG.appendChild(
          svgEl('rect', {
            x: 40,
            y: s.y,
            width: 180,
            height: 38,
            rx: 8,
            fill: hl > 0.1 ? s.color : '#f8fafc',
            stroke: hl > 0.1 ? s.border : '#e2e8f0',
            'stroke-width': 1.2,
          })
        );
        docG.appendChild(svgEl('text', { x: 48, y: s.y + 23, fill: '#1e293b', 'font-size': '10.3', 'font-weight': '600' }, s.txt));
      });
      sceneLayer.appendChild(docG);

      // Right Stage: Layer 1 Plane (Top) & Layer 0 Plane (Bottom)
      const l1Alpha = easeOutCubic(seg(lt, 8.2, 9.4));
      // Layer 1 Glass Plane
      const l1Plane = svgEl('g', { opacity: (0.28 + 0.72 * l1Alpha).toFixed(2) });
      l1Plane.appendChild(
        svgEl('polygon', {
          points: '310,104 900,104 868,214 278,214',
          fill: 'rgba(240, 253, 250, 0.9)',
          stroke: l1Alpha > 0.5 ? '#0d9488' : '#cbd5e1',
          'stroke-width': l1Alpha > 0.5 ? 1.8 : 1.2,
        })
      );
      l1Plane.appendChild(svgEl('text', { x: 322, y: 124, fill: '#0f766e', 'font-size': '11', 'font-weight': '700', 'font-family': 'JetBrains Mono, Noto Sans SC, sans-serif' }, c.a1_layer1));
      sceneLayer.appendChild(l1Plane);

      // Layer 0 Glass Plane
      sceneLayer.appendChild(
        svgEl('polygon', {
          points: '296,266 922,266 888,468 262,468',
          fill: 'rgba(255, 255, 255, 0.92)',
          stroke: '#cbd5e1',
          'stroke-width': 1.4,
        })
      );
      sceneLayer.appendChild(svgEl('text', { x: 308, y: 288, fill: '#475569', 'font-size': '11', 'font-weight': '700', 'font-family': 'JetBrains Mono, Noto Sans SC, sans-serif' }, c.a1_layer0));

      // Node initial (scattered) vs Leiden-clustered positions
      const clusterT = easeInOutCubic(seg(lt, 5.8, 7.6));
      const nodesData = [
        { id: 'D1', group: 'A', sx: 130, sy: 183, ix: 380, iy: 340, cx: 400, cy: 350, col: '#0d9488' },
        { id: 'D2', group: 'A', sx: 130, sy: 233, ix: 515, iy: 320, cx: 486, cy: 332, col: '#0d9488' },
        { id: 'D3', group: 'A', sx: 130, sy: 283, ix: 448, iy: 425, cx: 446, cy: 414, col: '#0d9488' },
        { id: 'D4', group: 'B', sx: 130, sy: 337, ix: 660, iy: 332, cx: 694, cy: 342, col: '#f59e0b' },
        { id: 'D5', group: 'B', sx: 130, sy: 387, ix: 785, iy: 345, cx: 784, cy: 348, col: '#f59e0b' },
        { id: 'D6', group: 'B', sx: 130, sy: 437, ix: 710, iy: 428, cx: 740, cy: 416, col: '#f59e0b' },
      ];

      const pos = {};
      nodesData.forEach((n, idx) => {
        const flyT = easeOutCubic(seg(lt, 0.3 + idx * 0.25, 1.4 + idx * 0.25));
        const mx = lerp(n.ix, n.cx, clusterT);
        const my = lerp(n.iy, n.cy, clusterT);
        pos[n.id] = { x: lerp(n.sx, mx, flyT), y: lerp(n.sy, my, flyT), op: flyT, col: n.col };
      });

      // Leiden Community Halos
      const haloOp = easeOutCubic(seg(lt, 6.2, 7.8));
      if (haloOp > 0.01) {
        const haloG = svgEl('g', { opacity: haloOp.toFixed(2) });
        haloG.appendChild(svgEl('ellipse', { cx: 444, cy: 368, rx: 102, ry: 74, fill: 'rgba(13,148,136,0.10)', stroke: '#0d9488', 'stroke-width': 1.8, 'stroke-dasharray': '6 4' }));
        haloG.appendChild(svgEl('text', { x: 444, y: 456, 'text-anchor': 'middle', fill: '#0f766e', 'font-size': '11.5', 'font-weight': '700' }, c.a1_comm_a));

        haloG.appendChild(svgEl('ellipse', { cx: 738, cy: 372, rx: 100, ry: 72, fill: 'rgba(245,158,11,0.11)', stroke: '#f59e0b', 'stroke-width': 1.8, 'stroke-dasharray': '6 4' }));
        haloG.appendChild(svgEl('text', { x: 738, y: 456, 'text-anchor': 'middle', fill: '#b45309', 'font-size': '11.5', 'font-weight': '700' }, c.a1_comm_b));
        sceneLayer.appendChild(haloG);
      }

      // Similarity Edges (strong vs weak pruned at tau=0.5)
      const edgeT = easeOutCubic(seg(lt, 2.8, 4.0));
      const pruneT = seg(lt, 4.3, 5.4);
      const strongEdges = [
        ['D1', 'D2', '0.87'], ['D2', 'D3', '0.84'], ['D1', 'D3', '0.79'],
        ['D4', 'D5', '0.86'], ['D5', 'D6', '0.82'], ['D4', 'D6', '0.77'],
      ];
      const weakEdges = [
        ['D2', 'D4', '0.21'], ['D3', 'D6', '0.18'],
      ];

      if (edgeT > 0.01) {
        strongEdges.forEach(([u, v, w]) => {
          const p1 = pos[u], p2 = pos[v];
          sceneLayer.appendChild(svgEl('line', {
            x1: p1.x, y1: p1.y, x2: p2.x, y2: p2.y,
            stroke: p1.col, 'stroke-width': 2.2, opacity: (0.7 * edgeT).toFixed(2),
          }));
          if (lt < 6.4) {
            sceneLayer.appendChild(svgEl('text', {
              x: (p1.x + p2.x) / 2, y: (p1.y + p2.y) / 2 - 5,
              'text-anchor': 'middle', fill: '#1e293b', 'font-size': '10', 'font-weight': '700', 'font-family': 'JetBrains Mono,monospace',
              style: 'paint-order:stroke;stroke:#ffffff;stroke-width:3.5px;stroke-linejoin:round;',
              opacity: (edgeT * (1 - seg(lt, 5.6, 6.4))).toFixed(2),
            }, w));
          }
        });
        weakEdges.forEach(([u, v, w]) => {
          const op = edgeT * (1 - pruneT);
          if (op > 0.02) {
            const p1 = pos[u], p2 = pos[v];
            sceneLayer.appendChild(svgEl('line', {
              x1: p1.x, y1: p1.y, x2: p2.x, y2: p2.y,
              stroke: '#94a3b8', 'stroke-width': 1.6, 'stroke-dasharray': '5 4', opacity: op.toFixed(2),
            }));
            sceneLayer.appendChild(svgEl('text', {
              x: (p1.x + p2.x) / 2, y: (p1.y + p2.y) / 2 - 4,
              'text-anchor': 'middle', fill: '#dc2626', 'font-size': '10', 'font-weight': '700', 'font-family': 'JetBrains Mono,monospace',
              style: 'paint-order:stroke;stroke:#ffffff;stroke-width:3.5px;stroke-linejoin:round;',
              opacity: op.toFixed(2),
            }, w + ' < τ'));
          }
        });
      }

      // Threshold sweep badge (top-right inside Layer 0 plane — zero overlap with Layer 0 title)
      if (lt >= 3.2 && lt <= 6.2) {
        const bOp = easeOutCubic(seg(lt, 3.2, 3.8)) * (1 - seg(lt, 5.5, 6.2));
        const bg = svgEl('g', { opacity: bOp.toFixed(2) });
        bg.appendChild(svgEl('rect', { x: 718, y: 274, width: 184, height: 24, rx: 12, fill: '#0f172a' }));
        bg.appendChild(svgEl('text', { x: 810, y: 290, 'text-anchor': 'middle', fill: '#5eead4', 'font-size': '11', 'font-weight': '700' }, c.a1_badge_nofour));
        sceneLayer.appendChild(bg);
      }

      // Draw Layer 0 Nodes
      nodesData.forEach((n) => {
        const p = pos[n.id];
        if (p.op < 0.02) return;
        const ng = svgEl('g', { opacity: p.op.toFixed(2) });
        ng.appendChild(svgEl('circle', { cx: p.x, cy: p.y, r: 21, fill: p.col, stroke: '#ffffff', 'stroke-width': 2.5 }));
        ng.appendChild(svgEl('text', { x: p.x, y: p.y + 4, 'text-anchor': 'middle', fill: '#ffffff', 'font-size': '12', 'font-weight': '800' }, n.id));
        // Mini embedding bars during embedding step
        const vecOp = easeOutCubic(seg(lt, 2.2, 2.8)) * (1 - seg(lt, 4.6, 5.4));
        if (vecOp > 0.02) {
          for (let b = 0; b < 4; b++) {
            const h = 4 + ((n.id.charCodeAt(1) * (b + 3)) % 9);
            ng.appendChild(svgEl('rect', {
              x: p.x + 24 + b * 4, y: p.y - h / 2, width: 2.5, height: h, rx: 1,
              fill: '#334155', opacity: vecOp.toFixed(2),
            }));
          }
        }
        attachTooltip(ng, n.id);
        sceneLayer.appendChild(ng);
      });

      // Community -> Layer 1 Summarization Beams + Diamond Summary Nodes
      const sumT = easeOutCubic(seg(lt, 8.6, 10.6));
      if (sumT > 0.01) {
        const sNodes = [
          { id: 'S1', cx: 444, cy: 164, fromX: 444, fromY: 300, col: '#0d9488', marker: 'url(#arrow-teal)', lbl: c.a1_s1_lbl },
          { id: 'S2', cx: 738, cy: 164, fromX: 738, fromY: 300, col: '#f59e0b', marker: 'url(#arrow-amber)', lbl: c.a1_s2_lbl },
        ];
        sNodes.forEach((s) => {
          const curY = lerp(s.fromY, 218, sumT);
          sceneLayer.appendChild(svgEl('line', {
            x1: s.fromX, y1: s.fromY, x2: s.cx, y2: curY,
            stroke: s.col, 'stroke-width': 2.2, 'stroke-dasharray': '5 4',
            'marker-end': s.marker, opacity: sumT.toFixed(2),
          }));
          // LLM summarizer pill mid-way
          const chipG = svgEl('g', { opacity: sumT.toFixed(2) });
          chipG.appendChild(svgEl('rect', { x: s.cx - 46, y: 242, width: 92, height: 22, rx: 11, fill: '#0f172a' }));
          chipG.appendChild(svgEl('text', { x: s.cx, y: 257, 'text-anchor': 'middle', fill: '#f8fafc', 'font-size': '10', 'font-weight': '700' }, c.a1_llm_chip));
          sceneLayer.appendChild(chipG);

          // Diamond Summary Node
          const dOp = easeOutCubic(seg(lt, 9.6, 10.8));
          if (dOp > 0.01) {
            const dg = svgEl('g', { opacity: dOp.toFixed(2) });
            const r = 22 * (0.7 + 0.3 * dOp);
            dg.appendChild(svgEl('polygon', {
              points: `${s.cx},${s.cy - r} ${s.cx + r},${s.cy} ${s.cx},${s.cy + r} ${s.cx - r},${s.cy}`,
              fill: '#0f172a', stroke: s.col, 'stroke-width': 3,
            }));
            dg.appendChild(svgEl('text', { x: s.cx, y: s.cy + 4, 'text-anchor': 'middle', fill: '#ffffff', 'font-size': '12', 'font-weight': '800' }, s.id));
            dg.appendChild(svgEl('text', { x: s.cx, y: s.cy + 37, 'text-anchor': 'middle', fill: '#0f172a', 'font-size': '11', 'font-weight': '700' }, s.lbl));
            attachTooltip(dg, s.id);
            sceneLayer.appendChild(dg);
          }
        });
      }

      // Ready Pill
      const readyOp = easeOutCubic(seg(lt, 10.8, 11.6));
      if (readyOp > 0.01) {
        const rg = svgEl('g', { opacity: readyOp.toFixed(2) });
        rg.appendChild(svgEl('rect', { x: 690, y: 110, width: 196, height: 26, rx: 13, fill: '#0d9488' }));
        rg.appendChild(svgEl('text', { x: 788, y: 127, 'text-anchor': 'middle', fill: '#ffffff', 'font-size': '11', 'font-weight': '700' }, '✓ ' + c.a1_ready));
        sceneLayer.appendChild(rg);
      }
    }

    // ---------- ACT 2 RENDERER (12s - 24s) ----------
    function renderAct2(lt) {
      const c = COPY[lang];
      actPillTxt.textContent = 'ACT 2 / 3';
      headTitle.textContent = c.a2_head;
      if (lt < 3.2) headSub.textContent = c.a2_sub_enc;
      else if (lt < 7.2) headSub.textContent = c.a2_sub_ret;
      else headSub.textContent = c.a2_sub_gen;

      // Top Query Box
      const qOp = easeOutCubic(seg(lt, 0.0, 0.9));
      const qG = svgEl('g', { opacity: qOp.toFixed(2) });
      qG.appendChild(svgEl('rect', { x: 28, y: 94, width: 472, height: 54, rx: 12, fill: '#0f172a' }));
      qG.appendChild(svgEl('text', { x: 44, y: 113, fill: '#5eead4', 'font-size': '10', 'font-weight': '700', 'font-family': 'JetBrains Mono, Noto Sans SC, sans-serif' }, c.a2_query_lbl));
      const fullQ = c.a2_query_text;
      const chars = Math.max(4, Math.floor(fullQ.length * clamp01(seg(lt, 0.2, 2.0))));
      qG.appendChild(svgEl('text', { x: 44, y: 134, fill: '#ffffff', 'font-size': '12.5', 'font-weight': '600' }, fullQ.slice(0, chars)));
      sceneLayer.appendChild(qG);

      // Left Compact 2-Layer Graph Index
      // Layer 1 plane
      sceneLayer.appendChild(svgEl('polygon', { points: '52,172 478,172 456,266 30,266', fill: 'rgba(240,253,250,0.92)', stroke: '#0d9488', 'stroke-width': 1.6 }));
      sceneLayer.appendChild(svgEl('text', { x: 60, y: 190, fill: '#0f766e', 'font-size': '10.5', 'font-weight': '700' }, 'LAYER 1 · Summaries'));
      // Layer 0 plane
      sceneLayer.appendChild(svgEl('polygon', { points: '44,296 492,296 468,468 20,468', fill: 'rgba(255,255,255,0.94)', stroke: '#cbd5e1', 'stroke-width': 1.4 }));
      sceneLayer.appendChild(svgEl('text', { x: 52, y: 315, fill: '#475569', 'font-size': '10.5', 'font-weight': '700' }, 'LAYER 0 · Chunks'));

      // Radar scan ripples from Query -> both layers
      if (lt >= 1.2 && lt <= 4.2) {
        const pulse = (lt - 1.2) % 1.4;
        const r = 18 + pulse * 140;
        const op = clamp01(1 - pulse / 1.4) * 0.55;
        sceneLayer.appendChild(svgEl('circle', { cx: 170, cy: 222, r: r.toFixed(1), fill: 'none', stroke: '#0d9488', 'stroke-width': 2.2, opacity: op.toFixed(2) }));
        sceneLayer.appendChild(svgEl('circle', { cx: 170, cy: 382, r: (r * 0.9).toFixed(1), fill: 'none', stroke: '#0d9488', 'stroke-width': 2.0, opacity: op.toFixed(2) }));
      }

      const hitT = easeOutCubic(seg(lt, 2.8, 4.2));
      // Layer 1 Diamonds
      const l1Nodes = [
        { id: 'S1', x: 165, y: 224, hit: true, score: '0.94', col: '#0d9488' },
        { id: 'S2', x: 350, y: 224, hit: false, score: '0.22', col: '#f59e0b' },
      ];
      l1Nodes.forEach((s) => {
        const dim = s.hit ? 1 : lerp(1, 0.25, hitT);
        const g = svgEl('g', { opacity: dim.toFixed(2) });
        if (s.hit && hitT > 0.2) {
          g.appendChild(svgEl('circle', { cx: s.x, cy: s.y, r: (24 + 6 * Math.sin(lt * 5)).toFixed(1), fill: 'rgba(13,148,136,0.18)' }));
        }
        g.appendChild(svgEl('polygon', { points: `${s.x},${s.y - 20} ${s.x + 20},${s.y} ${s.x},${s.y + 20} ${s.x - 20},${s.y}`, fill: '#0f172a', stroke: s.col, 'stroke-width': 2.8 }));
        g.appendChild(svgEl('text', { x: s.x, y: s.y + 4, 'text-anchor': 'middle', fill: '#fff', 'font-size': '11.5', 'font-weight': '800' }, s.id));
        if (hitT > 0.1) {
          g.appendChild(svgEl('text', { x: s.x + 28, y: s.y + 4, fill: s.hit ? '#0f766e' : '#94a3b8', 'font-size': '11', 'font-weight': '700', 'font-family': 'JetBrains Mono,monospace' }, s.score));
        }
        attachTooltip(g, s.id);
        sceneLayer.appendChild(g);
      });

      // Layer 0 Nodes
      const l0Nodes = [
        { id: 'D1', x: 112, y: 360, hit: false, score: '0.68', col: '#0d9488' },
        { id: 'D2', x: 205, y: 352, hit: true, score: '0.89', col: '#0d9488' },
        { id: 'D3', x: 162, y: 422, hit: true, score: '0.86', col: '#0d9488' },
        { id: 'D4', x: 326, y: 358, hit: false, score: '0.19', col: '#f59e0b' },
        { id: 'D5', x: 405, y: 364, hit: false, score: '0.14', col: '#f59e0b' },
        { id: 'D6', x: 366, y: 424, hit: false, score: '0.16', col: '#f59e0b' },
      ];
      // Edges
      [['D1','D2'],['D2','D3'],['D1','D3'],['D4','D5'],['D5','D6'],['D4','D6']].forEach(([u,v]) => {
        const a = l0Nodes.find(n => n.id === u), b = l0Nodes.find(n => n.id === v);
        sceneLayer.appendChild(svgEl('line', { x1: a.x, y1: a.y, x2: b.x, y2: b.y, stroke: a.col, 'stroke-width': 1.5, opacity: (a.col === '#0d9488' ? 0.55 : 0.2).toFixed(2) }));
      });
      l0Nodes.forEach((n) => {
        const dim = n.hit ? 1 : lerp(1, 0.28, hitT);
        const g = svgEl('g', { opacity: dim.toFixed(2) });
        if (n.hit && hitT > 0.2) {
          g.appendChild(svgEl('circle', { cx: n.x, cy: n.y, r: 23, fill: 'rgba(13,148,136,0.16)' }));
        }
        g.appendChild(svgEl('circle', { cx: n.x, cy: n.y, r: 17, fill: n.col, stroke: '#fff', 'stroke-width': 2 }));
        g.appendChild(svgEl('text', { x: n.x, y: n.y + 4, 'text-anchor': 'middle', fill: '#fff', 'font-size': '11', 'font-weight': '800' }, n.id));
        if (n.hit && hitT > 0.1) {
          g.appendChild(svgEl('text', { x: n.x + 22, y: n.y + 4, fill: '#0f766e', 'font-size': '10.5', 'font-weight': '700', 'font-family': 'JetBrains Mono,monospace' }, n.score));
        }
        attachTooltip(g, n.id);
        sceneLayer.appendChild(g);
      });

      // Right Top Panel: Cross-Layer Top-K Ranking
      const rankOp = easeOutCubic(seg(lt, 3.6, 4.6));
      if (rankOp > 0.01) {
        const rg = svgEl('g', { opacity: rankOp.toFixed(2) });
        rg.appendChild(svgEl('rect', { x: 526, y: 94, width: 408, height: 176, rx: 14, fill: '#ffffff', stroke: '#cbd5e1', 'stroke-width': 1.4 }));
        rg.appendChild(svgEl('text', { x: 544, y: 118, fill: '#0f172a', 'font-size': '11.5', 'font-weight': '800', 'font-family': 'JetBrains Mono, Noto Sans SC, sans-serif' }, c.a2_topk_title));

        const hits = [
          { y: 130, badge: 'L1', bcol: '#0f172a', score: '0.94', txt: c.a2_hit1, t0: 4.0 },
          { y: 174, badge: 'L0', bcol: '#0d9488', score: '0.89', txt: c.a2_hit2, t0: 4.6 },
          { y: 218, badge: 'L0', bcol: '#0d9488', score: '0.86', txt: c.a2_hit3, t0: 5.2 },
        ];
        hits.forEach((h) => {
          const st = easeOutCubic(seg(lt, h.t0, h.t0 + 0.7));
          if (st < 0.01) return;
          const dx = lerp(-24, 0, st);
          const hg = svgEl('g', { transform: `translate(${dx.toFixed(1)},0)`, opacity: st.toFixed(2) });
          hg.appendChild(svgEl('rect', { x: 542, y: h.y, width: 376, height: 36, rx: 8, fill: '#f0fdfa', stroke: '#99f6e4', 'stroke-width': 1.2 }));
          hg.appendChild(svgEl('rect', { x: 550, y: h.y + 7, width: 32, height: 22, rx: 6, fill: h.bcol }));
          hg.appendChild(svgEl('text', { x: 566, y: h.y + 22, 'text-anchor': 'middle', fill: '#fff', 'font-size': '10.5', 'font-weight': '800' }, h.badge));
          hg.appendChild(svgEl('text', { x: 590, y: h.y + 22, fill: '#1e293b', 'font-size': '11', 'font-weight': '600' }, h.txt));
          hg.appendChild(svgEl('text', { x: 906, y: h.y + 22, 'text-anchor': 'end', fill: '#0f766e', 'font-size': '11', 'font-weight': '800', 'font-family': 'JetBrains Mono,monospace' }, h.score));
          rg.appendChild(hg);
        });
        sceneLayer.appendChild(rg);

        // Connector arrows from Layer 1 & Layer 0 to Ranking box
        sceneLayer.appendChild(svgEl('path', { d: 'M 476,220 C 500,220 502,150 524,150', fill: 'none', stroke: '#0d9488', 'stroke-width': 2, 'stroke-dasharray': '5 4', 'marker-end': 'url(#arrow-teal)', opacity: rankOp.toFixed(2) }));
        sceneLayer.appendChild(svgEl('path', { d: 'M 484,366 C 506,366 504,212 524,212', fill: 'none', stroke: '#0d9488', 'stroke-width': 2, 'stroke-dasharray': '5 4', 'marker-end': 'url(#arrow-teal)', opacity: rankOp.toFixed(2) }));
      }

      // Right Bottom Panel: LLM Structured Answer Card
      const ansOp = easeOutCubic(seg(lt, 6.8, 7.8));
      if (ansOp > 0.01) {
        sceneLayer.appendChild(svgEl('line', { x1: 730, y1: 270, x2: 730, y2: 294, stroke: '#0d9488', 'stroke-width': 2.2, 'marker-end': 'url(#arrow-teal)', opacity: ansOp.toFixed(2) }));

        const ag = svgEl('g', { opacity: ansOp.toFixed(2) });
        ag.appendChild(svgEl('rect', { x: 526, y: 298, width: 408, height: 170, rx: 14, fill: '#ffffff', stroke: '#0d9488', 'stroke-width': 2 }));
        ag.appendChild(svgEl('rect', { x: 526, y: 298, width: 408, height: 32, rx: 14, fill: '#0d9488' }));
        ag.appendChild(svgEl('rect', { x: 526, y: 318, width: 408, height: 12, fill: '#0d9488' }));
        ag.appendChild(svgEl('text', { x: 544, y: 319, fill: '#ffffff', 'font-size': '11.5', 'font-weight': '800', 'font-family': 'JetBrains Mono, Noto Sans SC, sans-serif' }, c.a2_ans_title));

        // Streaming Reason text (clean 2-line split, never breaks numbers)
        const fullReason = c.a2_reason1 + '\n' + c.a2_reason2;
        const rLen = Math.floor(fullReason.length * clamp01(seg(lt, 7.4, 9.5)));
        const shownParts = fullReason.slice(0, rLen).split('\n');
        ag.appendChild(svgEl('text', { x: 544, y: 354, fill: '#334155', 'font-size': '11.8', 'font-weight': '500' }, shownParts[0] || ''));
        if (shownParts[1]) {
          ag.appendChild(svgEl('text', { x: 544, y: 374, fill: '#334155', 'font-size': '11.8', 'font-weight': '500' }, shownParts[1]));
        }

        // Decisive Answer Badge
        const aPop = easeOutCubic(seg(lt, 9.4, 10.2));
        if (aPop > 0.01) {
          const pillG = svgEl('g', { opacity: aPop.toFixed(2) });
          pillG.appendChild(svgEl('rect', { x: 544, y: 390, width: 178, height: 32, rx: 16, fill: '#0f172a' }));
          pillG.appendChild(svgEl('text', { x: 633, y: 410, 'text-anchor': 'middle', fill: '#5eead4', 'font-size': '13', 'font-weight': '800', 'font-family': 'JetBrains Mono, Noto Sans SC, sans-serif' }, c.a2_answer));
          ag.appendChild(pillG);
        }

        // Comparison Footer Pill
        const cmpOp = easeOutCubic(seg(lt, 10.3, 11.1));
        if (cmpOp > 0.01) {
          ag.appendChild(svgEl('rect', { x: 544, y: 432, width: 374, height: 24, rx: 6, fill: '#f1f5f9', opacity: cmpOp.toFixed(2) }));
          ag.appendChild(svgEl('text', { x: 731, y: 448, 'text-anchor': 'middle', fill: '#475569', 'font-size': '10.2', 'font-weight': '600', opacity: cmpOp.toFixed(2) }, c.a2_cmp));
        }
        sceneLayer.appendChild(ag);
      }
    }

    // ---------- ACT 3 RENDERER (24s - 36s) ----------
    function renderAct3(lt) {
      const c = COPY[lang];
      actPillTxt.textContent = 'ACT 3 / 3';
      headTitle.textContent = c.a3_head;
      if (lt < 4.0) headSub.textContent = c.a3_sub_data;
      else if (lt < 8.8) headSub.textContent = c.a3_sub_kl;
      else headSub.textContent = c.a3_sub_lora;

      // Left Panel: Progressive Contexts + Chosen vs Rejected Pairs
      const leftG = svgEl('g');
      leftG.appendChild(svgEl('rect', { x: 28, y: 94, width: 378, height: 392, rx: 14, fill: '#ffffff', stroke: '#cbd5e1', 'stroke-width': 1.4 }));
      leftG.appendChild(svgEl('text', { x: 46, y: 120, fill: '#0f172a', 'font-size': '11.5', 'font-weight': '800', 'font-family': 'JetBrains Mono, Noto Sans SC, sans-serif' }, c.a3_prog_title));

      const subsets = [
        { y: 136, lbl: 'C₁', docs: '[ S₁ ]', t0: 0.2 },
        { y: 174, lbl: 'C₂', docs: '[ S₁, D₂ ]', t0: 0.8 },
        { y: 212, lbl: 'C₃', docs: '[ S₁, D₂, D₃ ]', t0: 1.4 },
      ];
      subsets.forEach((s) => {
        const op = easeOutCubic(seg(lt, s.t0, s.t0 + 0.6));
        if (op < 0.01) return;
        const g = svgEl('g', { opacity: op.toFixed(2), transform: `translate(${lerp(-18, 0, op).toFixed(1)},0)` });
        g.appendChild(svgEl('rect', { x: 46, y: s.y, width: 342, height: 30, rx: 8, fill: '#f8fafc', stroke: '#cbd5e1', 'stroke-width': 1.2 }));
        g.appendChild(svgEl('rect', { x: 52, y: s.y + 5, width: 34, height: 20, rx: 5, fill: '#0d9488' }));
        g.appendChild(svgEl('text', { x: 69, y: s.y + 19, 'text-anchor': 'middle', fill: '#fff', 'font-size': '11', 'font-weight': '800' }, s.lbl));
        g.appendChild(svgEl('text', { x: 96, y: s.y + 19, fill: '#334155', 'font-size': '11.5', 'font-weight': '600', 'font-family': 'JetBrains Mono,monospace' }, 'Query + ' + s.docs));
        leftG.appendChild(g);
      });

      // Chosen vs Rejected Pair Cards
      const pairOp = easeOutCubic(seg(lt, 2.0, 3.0));
      if (pairOp > 0.01) {
        const pg = svgEl('g', { opacity: pairOp.toFixed(2) });
        // Chosen card
        pg.appendChild(svgEl('rect', { x: 46, y: 260, width: 342, height: 96, rx: 10, fill: '#f0fdfa', stroke: '#0d9488', 'stroke-width': 1.8 }));
        pg.appendChild(svgEl('text', { x: 60, y: 282, fill: '#0f766e', 'font-size': '11.5', 'font-weight': '800' }, c.a3_chosen_t));
        const cLines = c.a3_chosen_b.split('\n');
        pg.appendChild(svgEl('text', { x: 60, y: 306, fill: '#1e293b', 'font-size': '11', 'font-family': 'JetBrains Mono, Noto Sans SC, sans-serif' }, cLines[0]));
        pg.appendChild(svgEl('text', { x: 60, y: 332, fill: '#0f766e', 'font-size': '12', 'font-weight': '800', 'font-family': 'JetBrains Mono, Noto Sans SC, sans-serif' }, cLines[1]));

        // Rejected card
        pg.appendChild(svgEl('rect', { x: 46, y: 372, width: 342, height: 68, rx: 10, fill: '#fff1f2', stroke: '#f43f5e', 'stroke-width': 1.5, 'stroke-dasharray': '5 3' }));
        pg.appendChild(svgEl('text', { x: 60, y: 394, fill: '#be123c', 'font-size': '11.5', 'font-weight': '800' }, c.a3_rej_t));
        pg.appendChild(svgEl('text', { x: 60, y: 420, fill: '#881337', 'font-size': '12', 'font-family': 'JetBrains Mono,monospace' }, c.a3_rej_b));

        // Footnote
        pg.appendChild(svgEl('text', { x: 217, y: 466, 'text-anchor': 'middle', fill: '#64748b', 'font-size': '10.5', 'font-weight': '600' }, 'TRL DPOTrainer · loss_type="exo_pair" · lr=1e-5'));
        leftG.appendChild(pg);
      }
      sceneLayer.appendChild(leftG);

      // Right Top Panel: Live Reverse-KL (MSPA) vs Forward-KL (DPO) Distribution Morph
      const klOp = easeOutCubic(seg(lt, 3.6, 4.4));
      const trainProg = easeInOutCubic(seg(lt, 4.2, 8.6));
      if (klOp > 0.01) {
        sceneLayer.appendChild(svgEl('line', { x1: 406, y1: 215, x2: 432, y2: 215, stroke: '#0d9488', 'stroke-width': 2.2, 'marker-end': 'url(#arrow-teal)', opacity: klOp.toFixed(2) }));

        const kg = svgEl('g', { opacity: klOp.toFixed(2) });
        kg.appendChild(svgEl('rect', { x: 436, y: 94, width: 498, height: 220, rx: 14, fill: '#ffffff', stroke: '#cbd5e1', 'stroke-width': 1.4 }));
        kg.appendChild(svgEl('text', { x: 454, y: 118, fill: '#0f172a', 'font-size': '11.5', 'font-weight': '800', 'font-family': 'JetBrains Mono, Noto Sans SC, sans-serif' }, c.a3_dist_title));

        // Live Step & Metrics Pill (Real Colab T4 trajectory!)
        const stepNum = Math.round(75 * trainProg);
        const curLoss = (1.13 * Math.pow(0.00062, trainProg)).toFixed(trainProg > 0.6 ? 4 : 2);
        const curMargin = lerp(0.16, 8.30, trainProg).toFixed(2);
        kg.appendChild(svgEl('rect', { x: 670, y: 102, width: 252, height: 24, rx: 12, fill: '#0f172a' }));
        kg.appendChild(svgEl('text', { x: 796, y: 118, 'text-anchor': 'middle', fill: '#5eead4', 'font-size': '9.8', 'font-weight': '700', 'font-family': 'JetBrains Mono,monospace' },
          `Step ${stepNum}/75 · Loss ${curLoss} · Margin +${curMargin}`
        ));

        // Curve coordinates
        const x0 = 462, x1 = 910, yBase = 278, H = 128;
        kg.appendChild(svgEl('line', { x1: x0, y1: yBase, x2: x1, y2: yBase, stroke: '#cbd5e1', 'stroke-width': 1.2 }));

        // Target bimodal distribution p*
        const targetFn = (x) => 0.52 * Math.exp(-Math.pow(x + 1.5, 2) / 0.85) + 0.92 * Math.exp(-Math.pow(x - 1.5, 2) / 0.65);
        // DPO (Forward KL -> widens to cover both peaks)
        const dpoVar = lerp(1.6, 4.2, trainProg);
        const dpoMu = lerp(0.0, 0.3, trainProg);
        const dpoAmp = lerp(0.45, 0.56, trainProg);
        const dpoFn = (x) => dpoAmp * Math.exp(-Math.pow(x - dpoMu, 2) / dpoVar);
        // MSPA (Reverse KL -> sharpens & rises onto primary peak at x=+1.5)
        const msVar = lerp(2.2, 0.36, trainProg);
        const msMu = lerp(0.0, 1.52, trainProg);
        const msAmp = lerp(0.42, 1.0, trainProg);
        const msFn = (x) => msAmp * Math.exp(-Math.pow(x - msMu, 2) / msVar);

        kg.appendChild(svgEl('path', { d: buildAreaPath(dpoFn, x0, x1, yBase, H, 60), fill: 'rgba(244,63,94,0.12)' }));
        kg.appendChild(svgEl('path', { d: buildCurvePath(dpoFn, x0, x1, yBase, H, 60), fill: 'none', stroke: '#f43f5e', 'stroke-width': 2.2 }));

        kg.appendChild(svgEl('path', { d: buildAreaPath(msFn, x0, x1, yBase, H, 60), fill: 'rgba(13,148,136,0.22)' }));
        kg.appendChild(svgEl('path', { d: buildCurvePath(msFn, x0, x1, yBase, H, 60), fill: 'none', stroke: '#0d9488', 'stroke-width': 3 }));

        kg.appendChild(svgEl('path', { d: buildCurvePath(targetFn, x0, x1, yBase, H, 60), fill: 'none', stroke: '#64748b', 'stroke-width': 1.8, 'stroke-dasharray': '6 4' }));

        // Legend row
        kg.appendChild(svgEl('line', { x1: 468, y1: 298, x2: 490, y2: 298, stroke: '#64748b', 'stroke-width': 2, 'stroke-dasharray': '4 3' }));
        kg.appendChild(svgEl('text', { x: 496, y: 302, fill: '#475569', 'font-size': '10.5', 'font-weight': '600' }, c.a3_target_leg));

        kg.appendChild(svgEl('line', { x1: 586, y1: 298, x2: 608, y2: 298, stroke: '#f43f5e', 'stroke-width': 2.4 }));
        kg.appendChild(svgEl('text', { x: 614, y: 302, fill: '#be123c', 'font-size': '10.5', 'font-weight': '600' }, c.a3_dpo_leg));

        kg.appendChild(svgEl('line', { x1: 742, y1: 298, x2: 764, y2: 298, stroke: '#0d9488', 'stroke-width': 3 }));
        kg.appendChild(svgEl('text', { x: 770, y: 302, fill: '#0f766e', 'font-size': '10.5', 'font-weight': '700' }, c.a3_ms_leg));

        sceneLayer.appendChild(kg);
      }

      // Right Bottom Panel: Verified Colab T4 Ablation Bar Race (Table 3)
      const ablOp = easeOutCubic(seg(lt, 8.4, 9.2));
      if (ablOp > 0.01) {
        const bg = svgEl('g', { opacity: ablOp.toFixed(2) });
        bg.appendChild(svgEl('rect', { x: 436, y: 326, width: 498, height: 160, rx: 14, fill: '#ffffff', stroke: '#0d9488', 'stroke-width': 1.8 }));
        bg.appendChild(svgEl('text', { x: 454, y: 348, fill: '#0f172a', 'font-size': '11', 'font-weight': '800', 'font-family': 'JetBrains Mono, Noto Sans SC, sans-serif' }, c.a3_abl_title));

        // LoRA attached pill
        bg.appendChild(svgEl('rect', { x: 760, y: 332, width: 158, height: 22, rx: 11, fill: '#0d9488' }));
        bg.appendChild(svgEl('text', { x: 839, y: 347, 'text-anchor': 'middle', fill: '#ffffff', 'font-size': '10.5', 'font-weight': '700' }, c.a3_lora_badge));

        const rows = [
          { lbl: 'w/o Retrieval', val: 30.0, col: '#94a3b8' },
          { lbl: 'w/o Summarization', val: 65.5, col: '#f59e0b' },
          { lbl: 'w/o Training', val: 67.0, col: '#3b82f6' },
          { lbl: 'w/ DPO', val: 67.5, col: '#14b8a6' },
          { lbl: 'GraphMPA (MS)', val: 68.0, col: '#0d9488', bold: true },
        ];
        rows.forEach((r, i) => {
          const grow = easeOutCubic(seg(lt, 8.7 + i * 0.22, 9.7 + i * 0.22));
          const y = 362 + i * 24;
          const maxW = 290;
          const w = (r.val / 75.0) * maxW * grow;
          bg.appendChild(svgEl('text', { x: 454, y: y + 13, fill: r.bold ? '#0f766e' : '#334155', 'font-size': '11', 'font-weight': r.bold ? '800' : '600' }, r.lbl));
          bg.appendChild(svgEl('rect', { x: 584, y: y + 2, width: maxW, height: 14, rx: 4, fill: '#f1f5f9' }));
          bg.appendChild(svgEl('rect', { x: 584, y: y + 2, width: Math.max(2, w).toFixed(1), height: 14, rx: 4, fill: r.col }));
          bg.appendChild(svgEl('text', { x: 882, y: y + 13, fill: r.bold ? '#0f766e' : '#334155', 'font-size': '11', 'font-weight': '800', 'font-family': 'JetBrains Mono,monospace' }, (r.val * grow).toFixed(1) + '%'));
        });
        sceneLayer.appendChild(bg);
      }
    }

    function render(t) {
      currentTime = ((t % TOTAL_DURATION) + TOTAL_DURATION) % TOTAL_DURATION;
      if (t >= TOTAL_DURATION && !opts.loop) {
        currentTime = TOTAL_DURATION - 0.001;
        playing = false;
      }

      while (sceneLayer.firstChild) sceneLayer.removeChild(sceneLayer.firstChild);
      if (currentTime < 12.0) renderAct1(currentTime);
      else if (currentTime < 24.0) renderAct2(currentTime - 12.0);
      else renderAct3(currentTime - 24.0);

      updateChrome();
    }

    function tick(ts) {
      if (playing) {
        if (lastTs !== null) {
          const dt = Math.min(0.1, (ts - lastTs) / 1000) * speed;
          currentTime += dt;
          if (currentTime >= TOTAL_DURATION) {
            currentTime = opts.loop ? currentTime % TOTAL_DURATION : TOTAL_DURATION - 0.001;
            if (!opts.loop) playing = false;
          }
          render(currentTime);
        }
        lastTs = ts;
      } else {
        lastTs = null;
      }
      rafId = requestAnimationFrame(tick);
    }

    render(0);
    if (opts.autoplay) {
      rafId = requestAnimationFrame(tick);
    }

    return {
      duration: TOTAL_DURATION,
      seek(t) {
        playing = false;
        render(t);
      },
      play() {
        playing = true;
        lastTs = null;
        if (!rafId) rafId = requestAnimationFrame(tick);
        updateChrome();
      },
      pause() {
        playing = false;
        updateChrome();
      },
      setLang(newLang) {
        lang = newLang === 'zh' ? 'zh' : 'en';
        render(currentTime);
      },
      destroy() {
        if (rafId) cancelAnimationFrame(rafId);
      },
    };
  }

  global.GraphMPAStage = { mount, TOTAL_DURATION };
})(window);
