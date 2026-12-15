import { useEffect, useMemo, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { ArrowRight, BookOpen, CheckCircle2, CircleAlert, Clock3, Database, FileText, History, LoaderCircle, PanelLeft, Play, Plus, RefreshCw, Search, Settings, ShieldCheck, Upload, X } from 'lucide-react'
import './styles.css'

const API = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000/api'
type Status = 'queued' | 'running' | 'completed' | 'failed' | 'cancelled' | 'interrupted'
type Event = { timestamp: number; stage: string; message: string; data: Record<string, unknown> }
type Source = { id: string; title: string; url?: string; source_type: string; content_hash?: string; retrieved_at?: string }
type Evidence = { id: string; source_id: string; quote: string; page?: number; location?: string; start_time?: number; end_time?: number; is_verbatim: boolean; match_score: number }
type Claim = { id: string; claim_text: string; evidence_ids: string[]; confidence: number }
type Verdict = { claim_id: string; status: 'verified' | 'rejected' | 'uncertain'; confidence: number; reasoning: string; evidence_ids: string[] }
type Task = { id: string; index: number; assigned_agent?: string; assigned_provider: string; assigned_model?: string; credential_id?: string; status: string; error_code?: string; invocation?: { actual_provider?: string; actual_model?: string; fallback_used?: boolean; fallback_from?: string; credential_id?: string; latency_s?: number } }
type Review = { id: string; claim_id: string; reviewer_provider?: string; reviewer_model?: string; outcome?: 'supports'|'challenges'|'mixed'|'inconclusive'; status: string; rationale: string; error_code?: string }
type Result = { session_id?: string; plan: { topic: string }; research: { sources: Source[]; evidence: Evidence[]; claims: Claim[]; tasks?: Task[]; cross_model_reviews?: Review[] }; verification: { results: Verdict[]; verified_count: number; rejected_count: number; uncertain_count: number }; report: { content: string; claim_ids: string[]; source_ids: string[] } }
type Job = { id: string; session_id?: string; question: string; domain?: string; status: Status; current_stage?: string; created_at: number; updated_at?: number; events: Event[]; error?: string; result?: Result }
type SessionSummary = { session_id: string; job_id: string; status: Status; current_stage: string; question: string; domain: string | null; created_at: number; updated_at: number }

async function request<T>(path: string, options?: RequestInit): Promise<T> { const r = await fetch(`${API}${path}`, options); const body = await r.json().catch(() => ({})); if (!r.ok) throw new Error(body.detail || 'The ARGUS server could not complete that request.'); return body as T }
const title = (s: string) => s.replace(/(^|\s)\S/g, c => c.toUpperCase())
const time = (s: number) => new Date(s * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
const dateTime = (s: number) => new Date(s * 1000).toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })

function App() {
  const [page, setPage] = useState<'workspace' | 'progress' | 'report' | 'evidence' | 'history' | 'settings'>('workspace')
  const [question, setQuestion] = useState('')
  const [domain, setDomain] = useState('')
  const [routingPolicy, setRoutingPolicy] = useState('round_robin')
  const [preferredProvider, setPreferredProvider] = useState<string>('')
  const [files, setFiles] = useState<File[]>([])
  const [job, setJob] = useState<Job | null>(null)
  const [sessions, setSessions] = useState<SessionSummary[]>([])
  const [loadingSessions, setLoadingSessions] = useState(false)
  const [error, setError] = useState('')
  const [crossReview, setCrossReview] = useState(true)
  const [config, setConfig] = useState<{ provider: string; model: string; parallel_workers: string; routing?: { supported_policies?: string[] }; credentials?: { configured_counts?: Record<string, number> }; upload: { max_bytes: number; extensions: string[] } } | null>(null)
  const poll = useRef<number | null>(null)

  // Load public config & restore previous session from URL/localStorage
  useEffect(() => {
    request<typeof config>('/config/public')
      .then(setConfig)
      .catch(() => setError('ARGUS backend is unavailable. Start the API server, then refresh.'))

    const urlParams = new URLSearchParams(window.location.search)
    const initialSessionId = urlParams.get('session') || localStorage.getItem('argus_last_session_id')
    if (initialSessionId) {
      loadSession(initialSessionId, false)
    }
  }, [])

  // Poll active running jobs
  useEffect(() => {
    if (!job || !['queued', 'running'].includes(job.status)) return
    poll.current = window.setInterval(() => {
      request<Job>(`/research/${job.id}`)
        .then(updated => {
          setJob(updated)
          if (updated.status === 'completed' && page === 'progress') {
            setPage('report')
          }
        })
        .catch(e => setError(e.message))
    }, 1600)
    return () => {
      if (poll.current) window.clearInterval(poll.current)
    }
  }, [job?.id, job?.status, page])

  const fetchSessions = async () => {
    setLoadingSessions(true)
    try {
      const res = await request<{ sessions: SessionSummary[] }>('/sessions?limit=50')
      setSessions(res.sessions || [])
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Unable to load sessions history.')
    } finally {
      setLoadingSessions(false)
    }
  }

  const loadSession = async (sessionId: string, navigateToReport = true) => {
    setError('')
    try {
      const loaded = await request<Job>(`/research/${sessionId}`)
      setJob(loaded)
      localStorage.setItem('argus_last_session_id', sessionId)
      const url = new URL(window.location.href)
      url.searchParams.set('session', sessionId)
      window.history.replaceState({}, '', url.toString())

      if (navigateToReport) {
        if (loaded.status === 'completed' && loaded.result) {
          setPage('report')
        } else {
          setPage('progress')
        }
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to load session.')
    }
  }

  const resume = async (sessionId: string) => {
    setError('')
    try {
      const resumed = await request<Job>(`/research/${sessionId}/resume`, { method: 'POST' })
      setJob(resumed)
      setPage('progress')
      fetchSessions()
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to resume session.')
    }
  }

  const start = async () => {
    if (question.trim().length < 5) return setError('Enter a research question of at least five characters.')
    setError('')
    try {
      let created: Job
      const defaultProviders = config?.provider === 'groq' ? ['groq', 'gemini'] : ['gemini', 'groq']
      const routingPayload = {
        strategy: 'task_routing',
        providers: defaultProviders,
        max_workers: 4,
        cross_model_review: crossReview,
        max_reviews: 1,
        routing_policy: routingPolicy,
        preferred_provider: preferredProvider || undefined,
      }
      if (files.length) {
        const form = new FormData()
        form.append('question', question)
        if (domain) form.append('domain', domain)
        form.append('max_web_sources', '2')
        form.append('cross_model_review', String(crossReview))
        files.forEach(f => form.append('files', f))
        created = await request<Job>('/research/upload', { method: 'POST', body: form })
      } else {
        created = await request<Job>('/research', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ question, domain: domain || undefined, max_web_sources: 2, routing: routingPayload }),
        })
      }
      setJob(created)
      localStorage.setItem('argus_last_session_id', created.id)
      const url = new URL(window.location.href)
      url.searchParams.set('session', created.id)
      window.history.replaceState({}, '', url.toString())
      setPage('progress')
    } catch (e) { setError(e instanceof Error ? e.message : 'Unable to start research.') }
  }

  const cancel = async () => { if (job) setJob(await request<Job>(`/research/${job.id}/cancel`, { method: 'POST' })) }
  const download = (kind: 'json' | 'md') => { if (!job?.result) return; const content = kind === 'json' ? JSON.stringify(job.result, null, 2) : `# ${job.result.plan.topic}\n\n${job.result.report.content}`; const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([content], { type: kind === 'json' ? 'application/json' : 'text/markdown' })); a.download = `argus-${job.id}.${kind}`; a.click(); URL.revokeObjectURL(a.href) }
  
  const nav = [
    { key: 'workspace', icon: Search, label: 'Research workspace' },
    { key: 'progress', icon: LoaderCircle, label: 'Live progress' },
    { key: 'report', icon: FileText, label: 'Research report' },
    { key: 'evidence', icon: Database, label: 'Sources & evidence' },
    { key: 'history', icon: History, label: 'Saved sessions' },
    { key: 'settings', icon: Settings, label: 'Settings' },
  ] as const

  return (
    <main>
      <aside>
        <div className="brand"><ShieldCheck size={25}/><span>ARGUS</span></div>
        <p className="tagline">Autonomous Research & Grounded Understanding System</p>
        <nav>
          {nav.map(n => (
            <button
              key={n.key}
              className={page === n.key ? 'active' : ''}
              onClick={() => {
                setPage(n.key)
                if (n.key === 'history') fetchSessions()
              }}
            >
              <n.icon size={17}/>
              {n.label}
              {n.key === 'progress' && job?.status === 'running' && <i/>}
            </button>
          ))}
        </nav>
        <div className="sidebarFoot">
          <span>Database-persisted sessions</span>
          <span className={config ? 'online' : 'offline'}>{config ? 'API connected' : 'Connecting…'}</span>
        </div>
      </aside>
      <section className="content">
        <header>
          <div>
            <span className="eyebrow">RESEARCH ENVIRONMENT</span>
            <h1>
              {page === 'workspace' ? 'Start with a question.' :
               page === 'progress' ? 'Research in progress' :
               page === 'report' ? 'Grounded research report' :
               page === 'evidence' ? 'Evidence provenance' :
               page === 'history' ? 'Saved sessions & history' : 'Workspace settings'}
            </h1>
          </div>
          {job && (
            <div className={`status ${job.status}`}>
              {job.status === 'running' && <LoaderCircle size={15}/>} {title(job.status)}
            </div>
          )}
        </header>
        {error && <div className="alert"><CircleAlert size={18}/>{error}<button onClick={() => setError('')}><X size={16}/></button></div>}

        {page === 'workspace' && <Workspace {...{ question, setQuestion, domain, setDomain, files, setFiles, start, config, crossReview, setCrossReview, routingPolicy, setRoutingPolicy, preferredProvider, setPreferredProvider }} />}
        {page === 'progress' && <Progress job={job} cancel={cancel} report={() => setPage('report')} />}
        {page === 'report' && <ReportView job={job} evidence={() => setPage('evidence')} download={download} />}
        {page === 'evidence' && <EvidenceView job={job} />}
        {page === 'history' && (
          <HistoryView
            sessions={sessions}
            loading={loadingSessions}
            activeJobId={job?.id}
            onLoad={loadSession}
            onResume={resume}
            onRefresh={fetchSessions}
          />
        )}
        {page === 'settings' && <SettingsView config={config} />}
      </section>
    </main>
  )
}

function Workspace(p: {
  question: string
  setQuestion: (v: string) => void
  domain: string
  setDomain: (v: string) => void
  files: File[]
  setFiles: (f: File[]) => void
  start: () => void
  config: AppConfig
  crossReview: boolean
  setCrossReview: (v: boolean) => void
  routingPolicy: string
  setRoutingPolicy: (v: string) => void
  preferredProvider: string
  setPreferredProvider: (v: string) => void
}) {
  const pick = (e: React.ChangeEvent<HTMLInputElement>) => p.setFiles([...(e.target.files ? Array.from(e.target.files) : [])])
  return (
    <div className="workspace">
      <div className="hero">
        <span className="kicker"><BookOpen size={15}/> GROUNDED BY DESIGN</span>
        <h2>Move from question to auditable evidence.</h2>
        <p> multi-agent orchestration coordinates independent workers and verifies evidence-backed claims.</p>
      </div>
      <div className="composer">
        <label htmlFor="question">Research question</label>
        <textarea id="question" value={p.question} onChange={e => p.setQuestion(e.target.value)} placeholder="What would you like ARGUS to investigate?" />
        <div className="settingsRow">
          <input aria-label="Research domain (optional)" value={p.domain} onChange={e => p.setDomain(e.target.value)} placeholder="Optional domain (e.g. genomics)" />
          <select aria-label="Routing policy" value={p.routingPolicy} onChange={e => p.setRoutingPolicy(e.target.value)} style={{ padding: '8px 12px', borderRadius: '6px', border: '1px solid #ccc' }}>
            <option value="round_robin">Round-Robin Routing</option>
            <option value="capacity_aware">Capacity-Aware Routing</option>
            <option value="provider_preference">Provider Preference</option>
          </select>
          <label className="upload"><Upload size={16}/> Add sources<input type="file" multiple accept=".pdf,.txt,.md,.markdown,.html,.htm" onChange={pick}/></label>
          <button className="primary" onClick={p.start}>Start research <ArrowRight size={17}/></button>
        </div>
        <div style={{ display: 'flex', gap: '16px', alignItems: 'center', marginTop: '8px' }}>
          <label className="reviewToggle">
            <input type="checkbox" checked={p.crossReview} onChange={e => p.setCrossReview(e.target.checked)}/> Advisory Gemini/Groq cross-model review
          </label>
        </div>
        {p.files.length > 0 && <div className="fileList">{p.files.map(f => <span key={f.name}>{f.name}<button onClick={() => p.setFiles(p.files.filter(x => x !== f))}><X size={13}/></button></span>)}</div>}
        <small>Multi-model routing allocates tasks to authorized keys across providers. Cross-review is advisory, not evidence or final verification.</small>
      </div>
      <div className="stages">{['Plan', 'Discover', 'Extract', 'Review', 'Verify', 'Write'].map((x, i) => <div key={x}><b>0{i + 1}</b><span>{x}</span></div>)}</div>
    </div>
  )
}

type AppConfig = {
  provider: string
  model: string
  parallel_workers: string
  routing?: { supported_policies?: string[] }
  credentials?: { configured_counts?: Record<string, number> }
  upload: { max_bytes: number; extensions: string[] }
} | null

function Progress({ job, cancel, report }: { job: Job | null; cancel: () => void; report: () => void }) {
  if (!job) return <Empty text="Start a research session to see real pipeline events here." />
  const elapsed = Math.max(0, Math.floor(Date.now() / 1000 - job.created_at))
  const tasks = job.result?.research.tasks || []
  return (
    <div className="split">
      <div className="panel">
        <div className="jobQuestion">{job.question}</div>
        <div className="metric"><Clock3 size={18}/><span>Elapsed</span><strong>{Math.floor(elapsed / 60)}m {elapsed % 60}s</strong></div>
        {job.session_id && <small style={{ display: 'block', margin: '8px 0', opacity: 0.8 }}>Session ID: {job.session_id}</small>}
        {tasks.length > 0 && (
          <div className="taskList">
            <b>Routed tasks & attribution</b>
            {tasks.map(t => (
              <small key={t.id} style={{ display: 'block', margin: '4px 0' }}>
                #{t.index} · {t.assigned_agent || t.assigned_provider} ({t.assigned_model || 'default'}) · {t.status}
                {t.credential_id ? ` [key: ${t.credential_id}]` : ''}
                {t.invocation?.fallback_used ? ` → fallback from ${t.invocation.fallback_from}` : ''}
              </small>
            ))}
          </div>
        )}
        {job.status === 'running' && <button className="secondary danger" onClick={cancel}>Cancel research</button>}
        {job.status === 'completed' && <button className="primary" onClick={report}>Open report <ArrowRight size={16}/></button>}
        {job.status === 'failed' && <p className="failure">{job.error}</p>}
      </div>
      <div className="panel activity">
        <h3>Pipeline activity</h3>
        {job.events.map((e, i) => (
          <div className="event" key={`${e.timestamp}-${i}`}>
            <span className={e.stage}/>
            <div>
              <b>{title(e.stage)}</b>
              <p>{e.message}</p>
              {Object.keys(e.data).length > 0 && <small>{Object.entries(e.data).map(([k, v]) => `${k.replaceAll('_', ' ')}: ${v}`).join(' · ')}</small>}
            </div>
            <time>{time(e.timestamp)}</time>
          </div>
        ))}
      </div>
    </div>
  )
}

function ReportView({ job, evidence, download }: { job: Job | null; evidence: () => void; download: (x: 'json'|'md') => void }) {
  const r = job?.result
  if (!r) return <Empty text="A completed research job will appear here. ARGUS never substitutes sample reports." />
  const verdicts = new Map(r.verification.results.map(v => [v.claim_id, v]))
  return (
    <div className="report">
      <div className="reportHead">
        <div><span className="eyebrow">{r.plan.topic}</span><h2>{job?.question}</h2></div>
        <div><button className="secondary" onClick={() => download('md')}>Export Markdown</button><button className="secondary" onClick={() => download('json')}>JSON</button></div>
      </div>
      <article>
        <h3>Report</h3>
        {r.report.content.split('\n').filter(Boolean).map((line, i) => line.startsWith('#') ? <h3 key={i}>{line.replace(/^#+\s*/, '')}</h3> : <p key={i}>{line}</p>)}
      </article>
      <section className="findings">
        <div className="sectionTitle"><h3>Claim verification</h3><button className="link" onClick={evidence}>Inspect evidence <ArrowRight size={14}/></button></div>
        {r.research.claims.map(c => {
          const v = verdicts.get(c.id)
          return (
            <div className="claim" key={c.id}>
              <span className={`verdict ${v?.status || 'uncertain'}`}>{v?.status || 'uncertain'}</span>
              <div><b>{c.claim_text}</b><p>{v?.reasoning || 'No verification result is available.'}</p></div>
            </div>
          )
        })}
      </section>
    </div>
  )
}

function EvidenceView({ job }: { job: Job | null }) {
  const r = job?.result
  if (!r) return <Empty text="Source metadata and verbatim evidence will be shown for completed research." />
  const evidence = r.research.evidence
  const claims = r.research.claims
  return (
    <div className="evidence">
      {r.research.sources.map(s => (
        <div className="source" key={s.id}>
          <div>
            <span className="sourceType">{s.source_type}</span>
            <h3>{s.title}</h3>
            {s.url && (s.url.startsWith('http') ? <a href={s.url} target="_blank" rel="noreferrer">{s.url}</a> : <p>Uploaded document</p>)}
            <small>Source ID: {s.id} {s.content_hash && ` · Content hash: ${s.content_hash}`}</small>
          </div>
          {evidence.filter(e => e.source_id === s.id).map(e => (
            <blockquote key={e.id}>
              <span>VERBATIM EXCERPT {e.page ? `· Page ${e.page}` : ''}{e.location ? ` · ${e.location}` : ''}</span>
              {e.quote}
              <footer>Evidence ID: {e.id} · Referenced by {claims.filter(c => c.evidence_ids.includes(e.id)).length} claim(s)</footer>
            </blockquote>
          ))}
        </div>
      ))}
    </div>
  )
}

function HistoryView({
  sessions,
  loading,
  activeJobId,
  onLoad,
  onResume,
  onRefresh,
}: {
  sessions: SessionSummary[]
  loading: boolean
  activeJobId?: string
  onLoad: (id: string) => void
  onResume: (id: string) => void
  onRefresh: () => void
}) {
  return (
    <div className="history">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '20px' }}>
        <p style={{ margin: 0, color: '#aebed6' }}>
          All past research sessions saved in the SQLite database. Select any session to view its report or resume interrupted research.
        </p>
        <button className="secondary" onClick={onRefresh} style={{ display: 'inline-flex', gap: '6px', alignItems: 'center' }}>
          <RefreshCw size={14} className={loading ? 'animate-spin' : ''} /> Refresh
        </button>
      </div>

      {loading && sessions.length === 0 ? (
        <Empty text="Loading saved sessions from database…" />
      ) : sessions.length === 0 ? (
        <Empty text="No saved research sessions found. Run a research task to see it stored here." />
      ) : (
        <div className="historyList">
          {sessions.map(s => {
            const isActive = s.session_id === activeJobId
            const canResume = ['interrupted', 'failed', 'cancelled'].includes(s.status)
            return (
              <div
                key={s.session_id}
                className="historyItem"
                style={isActive ? { borderColor: '#6d8cff', background: '#122036' } : undefined}
              >
                <div className="historyMain">
                  <h4 className="historyTitle">{s.question}</h4>
                  <div className="historyMeta">
                    <span className={`status ${s.status}`}>{title(s.status)}</span>
                    <span>Stage: {s.current_stage || 'queued'}</span>
                    {s.domain && <span>Domain: {s.domain}</span>}
                    <span>Updated: {dateTime(s.updated_at)}</span>
                    <small style={{ opacity: 0.6 }}>ID: {s.session_id.slice(0, 8)}…</small>
                  </div>
                </div>
                <div className="historyActions">
                  {canResume && (
                    <button
                      className="primary"
                      onClick={() => onResume(s.session_id)}
                      style={{ padding: '7px 12px', fontSize: '12px' }}
                      title="Continue research from last checkpoint"
                    >
                      <Play size={13} /> Resume
                    </button>
                  )}
                  <button
                    className="secondary"
                    onClick={() => onLoad(s.session_id)}
                    style={{ padding: '7px 12px', fontSize: '12px' }}
                  >
                    {s.status === 'completed' ? 'Open Report' : 'Inspect'} <ArrowRight size={13} />
                  </button>
                </div>
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}

function SettingsView({ config }: { config: AppConfig }) {
  const counts = config?.credentials?.configured_counts || {}
  return (
    <div className="settings panel">
      <h3>Active configuration</h3>
      <p>These settings are read-only because ARGUS reads provider credentials and policy from the backend environment. No secrets are exposed to the browser.</p>
      <dl>
        <dt>Default LLM provider</dt>
        <dd>{config?.provider || 'Unavailable'}</dd>
        <dt>Default model</dt>
        <dd>{config?.model || 'Provider default'}</dd>
        <dt>Parallel workers</dt>
        <dd>{config?.parallel_workers || '4'}</dd>
        <dt>Active credentials summary</dt>
        <dd>{Object.keys(counts).length > 0 ? Object.entries(counts).map(([k, v]) => `${k.toUpperCase()}: ${v} key(s)`).join(', ') : 'Default environment keys'}</dd>
        <dt>Job storage</dt>
        <dd>SQLite database (WAL mode, persistent across restarts)</dd>
      </dl>
    </div>
  )
}
function Empty({ text }: { text: string }) { return <div className="empty"><FileText size={32}/><p>{text}</p></div> }
export default App

createRoot(document.getElementById('root')!).render(<App />)
