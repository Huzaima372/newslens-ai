import { useEffect, useState } from 'react'
import { API_URL, GITHUB_URL, classify, classifyBatch, getHealth, getModelInfo, pct, readStore, writeStore } from './api.js'
import { ArrowIcon, ChartIcon, ChipIcon, GitHubIcon, GlobeIcon, InfoIcon, ListIcon, Logo, ScanIcon, TrophyIcon } from './icons.jsx'

const ROUTES = { classify: 'Classify', model: 'Model', about: 'About' }
const HISTORY_KEY = 'newslens.history'
const TOPICS = {
  World: { color: '#2563eb', soft: '#eff6ff', Icon: GlobeIcon },
  Sports: { color: '#16a34a', soft: '#f0fdf4', Icon: TrophyIcon },
  Business: { color: '#d97706', soft: '#fffbeb', Icon: ChartIcon },
  'Sci/Tech': { color: '#7c3aed', soft: '#f5f3ff', Icon: ChipIcon },
}
const FALLBACK_EXAMPLES = [
  'NASA discovers pockets of water on Mars',
  'Local team wins the cricket tournament after thrilling final',
  'Stock market plunges amid global economic uncertainty',
  'UN Security Council votes on new sanctions',
]

function useRoute() {
  const read = () => {
    const r = window.location.hash.replace(/^#\/?/, '')
    return ROUTES[r] ? r : 'classify'
  }
  const [route, setRoute] = useState(read)
  useEffect(() => {
    const on = () => { setRoute(read()); window.scrollTo(0, 0) }
    window.addEventListener('hashchange', on)
    return () => window.removeEventListener('hashchange', on)
  }, [])
  return route
}

function useApi() {
  const [status, setStatus] = useState({ state: 'connecting' })
  const [info, setInfo] = useState(null)
  useEffect(() => {
    let alive = true
    let tries = 0
    async function check() {
      try {
        const h = await getHealth()
        if (!alive) return
        setStatus(h.model_loaded ? { state: 'online', models: h.models } : { state: 'offline', detail: h.error })
        if (h.model_loaded) getModelInfo().then((i) => alive && setInfo(i)).catch(() => {})
      } catch (e) {
        if (!alive) return
        tries += 1
        setStatus({ state: tries < 6 ? 'connecting' : 'offline', detail: e.message })
        if (tries < 6) setTimeout(check, 5000)
      }
    }
    check()
    return () => { alive = false }
  }, [])
  return { status, info }
}

function GitHubButton({ className = '', label = 'GitHub' }) {
  return (
    <a className={`github-btn ${className}`} href={GITHUB_URL} target="_blank" rel="noreferrer" aria-label="View the project on GitHub">
      <GitHubIcon size={17} /><span>{label}</span>
    </a>
  )
}

function StatusBadge({ status }) {
  const text = { online: 'Model online', connecting: 'Connecting…', offline: 'API offline' }[status.state]
  return <span className={`badge ${status.state}`} title={status.detail || API_URL}><i />{text}</span>
}

function TopicTag({ label, small }) {
  const t = TOPICS[label] || TOPICS.World
  return (
    <span className={`topic${small ? ' sm' : ''}`} style={{ '--tc': t.color, '--ts': t.soft }}>
      <t.Icon size={small ? 13 : 16} /> {label}
    </span>
  )
}

// --------------------------------------------------------------------------- //
// Classify page
// --------------------------------------------------------------------------- //
function Result({ r }) {
  const order = Object.entries(r.probabilities).sort((a, b) => b[1] - a[1])
  const t = TOPICS[r.label] || TOPICS.World
  return (
    <div className="card result-news" style={{ '--tc': t.color, '--ts': t.soft }}>
      <div className="eyebrow">{r.model_name}</div>
      <div className="verdict-row">
        <TopicTag label={r.label} />
        <span className="conf">{pct(r.confidence, 0)} confident</span>
      </div>
      <p className="quoted">“{r.text.length > 220 ? `${r.text.slice(0, 220)}…` : r.text}”</p>
      <div className="probs">
        {order.map(([label, p]) => (
          <div key={label} className="prob">
            <span className="prob-label">{label}</span>
            <span className="prob-bar"><span style={{ width: `${Math.max(p * 100, 0.5)}%`, background: TOPICS[label]?.color }} /></span>
            <span className="prob-val">{pct(p)}</span>
          </div>
        ))}
      </div>
      {r.keywords?.length > 0 && (
        <div className="why">
          <div className="why-title">Words that point to {r.label}</div>
          <div className="chips">{r.keywords.map((k) => <span key={k.term} className="kw">{k.term}</span>)}</div>
        </div>
      )}
      {Object.keys(r.all_models).length > 1 && (
        <div className="models">
          {Object.entries(r.all_models).map(([k, m]) => (
            <div key={k} className={k === r.model ? 'active' : ''}><span>{m.name}</span><b>{m.label} · {pct(m.confidence, 0)}</b></div>
          ))}
        </div>
      )}
      {r.confidence < 0.6 && <p className="note"><InfoIcon size={14} /><span>Low confidence: this text may mix topics or not be a news headline.</span></p>}
    </div>
  )
}

function ClassifyPage({ status, info }) {
  const [mode, setMode] = useState('single')
  const [text, setText] = useState('')
  const [model, setModel] = useState('')
  const [result, setResult] = useState(null)
  const [batch, setBatch] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [history, setHistory] = useState(() => readStore(HISTORY_KEY, []))
  const examples = info?.examples?.length ? info.examples.map((e) => e.text) : FALLBACK_EXAMPLES
  const models = info ? Object.entries(info.models).filter(([k]) => info.loaded_models?.includes(k)) : []
  const lines = text.split('\n').map((l) => l.trim()).filter(Boolean)

  function remember(items) {
    const next = [...items.map((r) => ({ at: Date.now() + Math.random(), text: r.text, label: r.label, conf: r.confidence })), ...history].slice(0, 8)
    setHistory(next)
    writeStore(HISTORY_KEY, next)
  }

  async function run(input = text, runMode = mode) {
    const value = input.trim()
    if (!value || loading) return
    setLoading(true)
    setError('')
    try {
      if (runMode === 'batch') {
        const many = value.split('\n').map((l) => l.trim()).filter(Boolean).slice(0, 50)
        const out = await classifyBatch(many, model)
        setBatch(out.results)
        setResult(null)
        remember(out.results.slice(0, 3))
      } else {
        const r = await classify(value, model)
        setResult(r)
        setBatch(null)
        remember([r])
      }
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  function pickExample(ex) {
    setMode('single')
    setText(ex)
    run(ex, 'single')
  }

  return (
    <>
      <section className="hero">
        <div>
          <span className="kicker">NLP · Text classification</span>
          <h1>What is this news story about?</h1>
          <p>Paste a headline or a short article. The model sorts it into World, Sports, Business or Sci/Tech, and shows which words decided it.</p>
        </div>
        <GitHubButton className="lg" label="View source on GitHub" />
      </section>

      <div className="analyze">
        <div className="card">
          <div className="seg" role="tablist">
            <button role="tab" aria-selected={mode === 'single'} className={mode === 'single' ? 'on' : ''} onClick={() => setMode('single')}><ScanIcon size={15} /> One headline</button>
            <button role="tab" aria-selected={mode === 'batch'} className={mode === 'batch' ? 'on' : ''} onClick={() => setMode('batch')}><ListIcon size={15} /> Many (one per line)</button>
          </div>
          <textarea
            className="news-input"
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => { if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) run() }}
            placeholder={mode === 'single' ? 'e.g. Apple unveils a new iPhone with a faster chip' : 'Paste up to 50 headlines, one per line'}
            rows={mode === 'single' ? 4 : 8}
            maxLength={mode === 'single' ? 5000 : 50000}
            aria-label="News text"
          />
          <div className="controls">
            {models.length > 1 ? (
              <label className="select">
                <span>Model</span>
                <select value={model} onChange={(e) => setModel(e.target.value)}>
                  <option value="">Best model (auto)</option>
                  {models.map(([k, m]) => <option key={k} value={k}>{m.name}</option>)}
                </select>
              </label>
            ) : <span className="tiny">{mode === 'batch' ? `${lines.length} headline${lines.length === 1 ? '' : 's'} · ` : ''}Ctrl/⌘ + Enter to classify</span>}
            <button className="btn primary" disabled={loading || !text.trim() || status.state === 'offline'} onClick={() => run()}>
              <ScanIcon size={17} /> {loading ? (status.state === 'online' ? 'Classifying…' : 'Waking up server…') : mode === 'batch' ? `Classify ${lines.length || ''}`.trim() : 'Classify'}
            </button>
          </div>
          {error && <div className="alert">{error}</div>}

          <div className="samples">
            <div className="samples-head">Try a real AG News test headline</div>
            <div className="example-list">
              {examples.slice(0, 8).map((ex) => (
                <button key={ex} className="example" onClick={() => pickExample(ex)} disabled={loading}>{ex}</button>
              ))}
            </div>
          </div>
        </div>

        <aside className="side">
          {result && <Result r={result} />}
          {batch && (
            <div className="card batch">
              <div className="history-head"><h3>{batch.length} classified</h3><span className="tiny">{Object.entries(batch.reduce((a, r) => ({ ...a, [r.label]: (a[r.label] || 0) + 1 }), {})).map(([k, v]) => `${k} ${v}`).join(' · ')}</span></div>
              <ul>
                {batch.map((r, i) => (
                  <li key={i}><TopicTag label={r.label} small /><span className="h-name" title={r.text}>{r.text}</span><b>{pct(r.confidence, 0)}</b></li>
                ))}
              </ul>
            </div>
          )}
          {!result && !batch && (
            <div className="card empty">
              <div className="empty-icon"><ScanIcon size={26} /></div>
              <h2>No text classified yet</h2>
              <p>Type a headline or pick one of the examples.</p>
              <div className="topic-row">{Object.keys(TOPICS).map((t) => <TopicTag key={t} label={t} small />)}</div>
            </div>
          )}
          {history.length > 0 && (
            <div className="card history">
              <div className="history-head">
                <h3>Recent</h3>
                <button className="link" onClick={() => { setHistory([]); writeStore(HISTORY_KEY, []) }}>Clear</button>
              </div>
              <ul>
                {history.map((h) => (
                  <li key={h.at}><TopicTag label={h.label} small /><span className="h-name" title={h.text}>{h.text}</span><b>{pct(h.conf, 0)}</b></li>
                ))}
              </ul>
              <p className="tiny">Saved in this browser only.</p>
            </div>
          )}
        </aside>
      </div>
    </>
  )
}

// --------------------------------------------------------------------------- //
// Model page
// --------------------------------------------------------------------------- //
function Confusion({ m, classes }) {
  const max = Math.max(...m.flat())
  return (
    <div className="cm4" style={{ gridTemplateColumns: `90px repeat(${classes.length}, 1fr)` }}>
      <span />
      {classes.map((c) => <span key={c} className="h">{c}</span>)}
      {m.map((row, i) => [
        <span key={`r${i}`} className="h left">{classes[i]}</span>,
        ...row.map((v, j) => (
          <span key={`${i}${j}`} className={`cell ${i === j ? 'diag' : ''}`}
            style={{ background: i === j ? `rgba(79,70,229,${0.12 + 0.6 * v / max})` : v ? `rgba(225,29,72,${Math.min(0.08 + v / 300, 0.5)})` : '#fafafa' }}>{v}</span>
        )),
      ])}
    </div>
  )
}

function ModelPage({ info }) {
  if (!info) return <div className="card muted">Loading model details…</div>
  const classes = info.classes
  const keys = Object.keys(info.models).filter((k) => info.loaded_models.includes(k))
  const main = info.models[info.default_model]
  const orig = info.original_notebook
  const rows = [
    [`Original notebook (${orig.model.split('/').pop()}, ${orig.epochs} epochs)`, orig.test_accuracy, null, orig.test_f1_weighted],
    ...keys.map((k) => [info.models[k].name, info.models[k].test_full_text.accuracy, info.models[k].test_headline_only.accuracy, info.models[k].test_full_text.f1_weighted]),
  ]
  const hist = main.test_headline_only.confidence_hist
  const hmax = Math.max(...hist.counts)
  return (
    <div className="stack">
      <div className="card">
        <h1>How accurate is it?</h1>
        <p className="lead">
          Measured on the official AG News <b>test set</b> ({info.dataset.test.toLocaleString()} articles the model never saw). People usually
          type just a headline, so accuracy on <b>headlines alone</b> is shown too. The site uses <b>{main.name}</b>.
        </p>
        <div className="stats">
          <div><b>{pct(main.test_full_text.accuracy)}</b><span>accuracy · full articles</span></div>
          <div><b>{pct(main.test_headline_only.accuracy)}</b><span>accuracy · headlines only</span></div>
          <div><b>{pct(main.test_headline_only.share_confident_80, 0)}</b><span>headlines with ≥ 80% confidence</span></div>
          <div><b>{pct(main.test_headline_only.accuracy_when_confident_80)}</b><span>accuracy when ≥ 80% confident</span></div>
        </div>
        <div className="table-wrap">
          <table>
            <thead><tr><th>Model</th><th>Accuracy · full article</th><th>Accuracy · headline only</th><th>Weighted F1</th></tr></thead>
            <tbody>
              {rows.map(([name, a, h, f]) => (
                <tr key={name}><td>{name}</td><td>{pct(a)}</td><td>{h == null ? '–' : pct(h)}</td><td>{pct(f)}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="tiny">
          The original notebook's README reported ~95%; its actual result was {pct(orig.test_accuracy)}, and that checkpoint was picked on the
          test set itself. {keys.includes('bert') ? '' : 'Run ml/bert_train_and_export.ipynb to add a fine-tuned BERT model for comparison.'}
        </p>
      </div>

      <div className="two">
        <div className="card">
          <h2>Confusion matrix</h2>
          <p className="tiny">Full test articles · rows = true topic, columns = predicted.</p>
          <Confusion m={main.test_full_text.confusion_matrix} classes={classes} />
          <p className="tiny">Most mistakes are between Business and Sci/Tech (tech-company and market stories).</p>
        </div>
        <div className="card">
          <h2>Per topic</h2>
          <p className="tiny">F1 score on full test articles.</p>
          <ul className="features">
            {classes.map((c) => {
              const f = main.test_full_text.per_class[c]['f1-score']
              return (
                <li key={c}><span className="f-label"><TopicTag label={c} small /></span>
                  <span className="f-bar"><span style={{ width: `${f * 100}%`, background: TOPICS[c].color }} /></span>
                  <span className="f-val">{pct(f)}</span></li>
              )
            })}
          </ul>
          <h3 className="sub-h">Confidence on headlines</h3>
          <div className="histo">
            {hist.counts.map((n, i) => <span key={i} style={{ height: `${(n / hmax) * 100}%` }} title={`${hist.edges[i]}–${hist.edges[i + 1]}: ${n}`} />)}
          </div>
          <div className="histo-axis"><span>0%</span><span>50%</span><span>100%</span></div>
        </div>
      </div>

      {info.models.tfidf?.top_terms && (
        <div className="card">
          <h2>Most telling words per topic</h2>
          <p className="tiny">Words and two-word phrases with the strongest weights in the TF-IDF model. AG News covers news from about 2004, hence names like Arafat or Yukos.</p>
          <div className="terms">
            {classes.map((c) => (
              <div key={c}><TopicTag label={c} small /><div className="chips">{info.models.tfidf.top_terms[c].slice(0, 12).map((t) => <span key={t} className="kw">{t}</span>)}</div></div>
            ))}
          </div>
        </div>
      )}
      <p className="tiny center">Trained {info.trained_at} · scikit-learn {info.sklearn_version}</p>
    </div>
  )
}

// --------------------------------------------------------------------------- //
function AboutPage() {
  return (
    <div className="card prose">
      <h1>About NewsLens AI</h1>
      <p>
        NewsLens AI is the news topic classification project of a DevelopersHub Corporation machine-learning internship. It sorts news
        text into four topics, <b>World, Sports, Business and Sci/Tech</b>, using the AG News dataset.
      </p>
      <h2>How it works</h2>
      <ol>
        <li><b>Data:</b> AG News, 120,000 training and 7,600 test articles (title + short description), 4 balanced topics.</li>
        <li><b>Main model:</b> TF-IDF features of words and two-word phrases plus logistic regression. It is fast, small and explainable, which is how the site can show which words decided each prediction.</li>
        <li><b>Headlines:</b> training includes a headline-only copy of every article, so short inputs work much better (88% instead of 83% on test headlines).</li>
        <li><b>BERT (optional):</b> a fine-tuned BERT-mini exported to ONNX. The site uses it by default only if it beats TF-IDF on headlines.</li>
      </ol>
      <h2>What was fixed from the first version</h2>
      <ul>
        <li>The README claimed ~95% accuracy; the notebook actually reached 91.0%, and its summary still said "~XX%".</li>
        <li>The test set was also used to choose the best checkpoint. It is now kept for the final score only.</li>
        <li>The saved model returned <code>LABEL_0…3</code> instead of topic names.</li>
        <li>Accuracy on headlines, what people actually type, had never been measured.</li>
      </ul>
      <h2>Limitations</h2>
      <p>AG News articles are from around 2004, and there are only four topics. Entertainment, health or politics-only stories are forced into the closest of the four, and the confidence shows that.</p>
      <h2>Credits</h2>
      <ul>
        <li>AG News: Zhang, Zhao &amp; LeCun, <i>Character-level Convolutional Networks for Text Classification</i> (2015)</li>
        <li>BERT-mini: Turc et al., <i>Well-Read Students Learn Better</i> (2019)</li>
        <li>Built with scikit-learn, ONNX Runtime, FastAPI and React</li>
      </ul>
      <div className="about-actions">
        <GitHubButton label="View source on GitHub" className="lg" />
        <a className="btn ghost" href={`${API_URL}/docs`} target="_blank" rel="noreferrer">API docs <ArrowIcon size={15} /></a>
      </div>
    </div>
  )
}

// --------------------------------------------------------------------------- //
export default function App() {
  const route = useRoute()
  const { status, info } = useApi()
  return (
    <div className="app">
      <header className="topbar">
        <div className="topbar-inner">
          <a className="brand" href="#/classify"><Logo size={30} /><span>NewsLens <b>AI</b></span></a>
          <nav>{Object.entries(ROUTES).map(([k, l]) => <a key={k} href={`#/${k}`} className={route === k ? 'active' : ''}>{l}</a>)}</nav>
          <div className="top-actions"><StatusBadge status={status} /><GitHubButton /></div>
        </div>
      </header>
      <main className="container">
        {route === 'classify' && <ClassifyPage status={status} info={info} />}
        {route === 'model' && <ModelPage info={info} />}
        {route === 'about' && <AboutPage />}
      </main>
      <footer className="footer">
        <span>NewsLens AI · DHC internship project</span>
        <a href={GITHUB_URL} target="_blank" rel="noreferrer"><GitHubIcon size={14} /> Source code</a>
      </footer>
    </div>
  )
}
