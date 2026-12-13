import { Link } from "react-router-dom";
import {
  ArrowDown,
  ArrowRight,
  ArrowUpRight,
  BookOpenCheck,
  Check,
  ChevronRight,
  CircleHelp,
  ClipboardCheck,
  FileSearch,
  FileText,
  GitBranch,
  Layers3,
  LockKeyhole,
  Scale,
  SearchCheck,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import "./landing.css";

const GITHUB_URL = "https://github.com/piu3574/ClauseGuard";

const workflow = [
  {
    number: "01",
    title: "Upload",
    description: "Add an organizational policy and the vendor agreement you want to review.",
    Icon: FileText,
  },
  {
    number: "02",
    title: "Retrieve",
    description: "Find contract passages with semantic search and PostgreSQL full-text search.",
    Icon: SearchCheck,
  },
  {
    number: "03",
    title: "Analyse",
    description: "Compare each policy requirement with relevant contract language and its conditions.",
    Icon: Scale,
  },
  {
    number: "04",
    title: "Review",
    description: "Open source-linked findings and inspect validated passages in the original PDFs.",
    Icon: BookOpenCheck,
  },
];

const features = [
  {
    number: "01",
    title: "Hybrid retrieval",
    description: "Combines pgvector semantic similarity with PostgreSQL full-text search, then merges ranked results with Reciprocal Rank Fusion.",
    Icon: Layers3,
    tone: "sage",
  },
  {
    number: "02",
    title: "Evidence-backed findings",
    description: "Assessment citations are tied back to retrieved source passages and checked against the originating documents.",
    Icon: ClipboardCheck,
    tone: "ivory",
  },
  {
    number: "03",
    title: "PDF citations",
    description: "Page references and exact source offsets connect a finding to its policy and contract evidence.",
    Icon: FileSearch,
    tone: "sage",
  },
  {
    number: "04",
    title: "Source highlighting",
    description: "Validated word coordinates can highlight mapped passages in the original PDF comparison view.",
    Icon: Sparkles,
    tone: "ivory",
  },
];

const architecture = [
  { label: "Application", value: "React · FastAPI" },
  { label: "Document parsing", value: "PyMuPDF" },
  { label: "Embeddings", value: "Sentence Transformers · 384 dimensions" },
  { label: "Retrieval", value: "PostgreSQL full-text · pgvector · RRF" },
  { label: "Persistence", value: "PostgreSQL · SQLAlchemy" },
  { label: "Assessment", value: "Ollama · Gemini · OpenAI-compatible" },
];

function Brand({ light = false }) {
  return (
    <span className={`landing-brand${light ? " landing-brand-light" : ""}`}>
      <span className="landing-brand-mark"><ShieldCheck size={19} strokeWidth={1.9} aria-hidden="true" /></span>
      <span>Clause<span className="landing-brand-accent">Guard</span></span>
    </span>
  );
}

function ProductPreview() {
  return (
    <div className="preview-stage" aria-label="Illustrative preview of the ClauseGuard evidence review workspace">
      <div className="preview-orbit preview-orbit-one" />
      <div className="preview-orbit preview-orbit-two" />
      <div className="preview-window">
        <div className="preview-window-top">
          <div className="preview-window-brand"><span className="preview-mini-mark"><ShieldCheck size={13} /></span> ClauseGuard</div>
          <span className="preview-window-dots" aria-hidden="true"><i /><i /><i /></span>
        </div>
        <div className="preview-window-body">
          <div className="preview-sidebar" aria-hidden="true">
            <span className="preview-side-active"><Layers3 size={14} /></span>
            <span><FileText size={14} /></span>
            <span><ClipboardCheck size={14} /></span>
          </div>
          <div className="preview-main">
            <div className="preview-breadcrumb">POLICY REVIEW <ChevronRight size={12} /> EVIDENCE</div>
            <div className="preview-title-row">
              <div><span className="preview-small-label">FINDING DETAIL</span><strong>Requirement comparison</strong></div>
              <span className="preview-review-pill"><CircleHelp size={12} /> Needs review</span>
            </div>
            <div className="preview-columns">
              <div className="preview-document preview-policy">
                <div className="preview-doc-head"><span><FileText size={13} /> POLICY</span><small>PAGE 04</small></div>
                <div className="preview-lines"><i /><i /><i className="line-short" /></div>
                <div className="preview-highlight preview-highlight-policy">Evidence must be available on request.</div>
                <div className="preview-lines preview-lines-bottom"><i /><i className="line-mid" /></div>
              </div>
              <div className="preview-document preview-contract">
                <div className="preview-doc-head"><span><FileText size={13} /> CONTRACT</span><small>PAGE 12</small></div>
                <div className="preview-lines"><i /><i className="line-mid" /></div>
                <div className="preview-highlight preview-highlight-contract">Provider may share a general description.</div>
                <div className="preview-lines preview-lines-bottom"><i /><i /><i className="line-short" /></div>
              </div>
            </div>
            <div className="preview-citation"><span className="preview-citation-check"><Check size={12} /></span><span><strong>Source references attached</strong><small>Policy and contract evidence remain distinct</small></span><ArrowUpRight size={14} /></div>
          </div>
        </div>
      </div>
      <span className="preview-caption"><span /> Illustrative evidence review workspace</span>
      <div className="preview-stamp"><span>POLICY</span><span className="preview-stamp-line" /><span>CONTRACT</span></div>
    </div>
  );
}

export default function LandingPage() {
  return (
    <div className="landing-page">
      <a className="landing-skip-link" href="#main-content">Skip to content</a>
      <header className="landing-nav">
        <div className="landing-nav-inner">
          <Link to="/" className="landing-brand-link" aria-label="ClauseGuard home"><Brand /></Link>
          <nav className="landing-nav-links" aria-label="Main navigation">
            <a href="#how-it-works">How it works</a>
            <a href="#features">Features</a>
            <a href="#architecture">Architecture</a>
            <a href={GITHUB_URL} target="_blank" rel="noreferrer">GitHub <ArrowUpRight size={13} aria-hidden="true" /></a>
          </nav>
          <Link className="landing-nav-cta" to="/app">Try it live <ArrowRight size={15} aria-hidden="true" /></Link>
        </div>
      </header>

      <main id="main-content">
        <section className="landing-hero" aria-labelledby="hero-title">
          <div className="landing-hero-grid">
            <div className="landing-hero-copy">
              <p className="landing-eyebrow"><span className="eyebrow-rule" /> CONTRACT REVIEW, GROUNDED IN EVIDENCE</p>
              <h1 id="hero-title">Every contract has a story. <em>Make sure the evidence supports it.</em></h1>
              <p className="landing-hero-description">ClauseGuard compares organizational policy requirements with vendor contract language, then brings the supporting passages into view.</p>
              <div className="landing-hero-actions">
                <Link className="landing-button landing-button-primary" to="/app">Try it live <ArrowRight size={17} /></Link>
                <a className="landing-button landing-button-secondary" href="#how-it-works">Explore how it works <ArrowDown size={15} /></a>
              </div>
              <div className="landing-hero-note"><span className="landing-note-icon"><LockKeyhole size={14} /></span><span>Source-linked analysis. Human-led decisions.</span></div>
            </div>
            <div className="landing-hero-visual"><ProductPreview /></div>
          </div>
          <div className="landing-hero-bottom"><span>POLICY <b>×</b> CONTRACT</span><span>SCROLL TO EXPLORE <ArrowDown size={13} /></span></div>
        </section>

        <section className="landing-intro-section" aria-labelledby="intro-title">
          <div className="landing-section-wrap landing-intro-grid">
            <p className="landing-eyebrow"><span className="eyebrow-rule" /> THE REVIEW GAP</p>
            <div className="landing-intro-copy">
              <h2 id="intro-title">A confident conclusion is only useful when you can <em>trace the clause behind it.</em></h2>
              <p>Manual reviews make it hard to keep requirements, exceptions and contract language together. ClauseGuard organizes the comparison requirement by requirement, with source passages available for a reviewer to inspect.</p>
            </div>
          </div>
          <div className="landing-section-wrap landing-problem-grid">
            <article className="problem-card problem-card-muted">
              <span className="problem-card-kicker">WITHOUT A SOURCE TRAIL</span>
              <h3>Important context gets lost in the handoff.</h3>
              <p>A clause can look sufficient until a deadline, exception or condition changes what it actually promises.</p>
              <div className="problem-lines" aria-hidden="true"><i /><i /><i /><i /></div>
            </article>
            <article className="problem-card problem-card-green">
              <span className="problem-card-kicker">WITH CLAUSEGUARD</span>
              <h3>Keep the requirement beside its evidence.</h3>
              <p>Review the policy language, retrieved contract passages, assessment and source location in one connected workflow.</p>
              <span className="problem-card-link">Evidence-led review <ArrowRight size={14} /></span>
            </article>
          </div>
        </section>

        <section className="landing-workflow-section" id="how-it-works" aria-labelledby="workflow-title">
          <div className="landing-section-wrap">
            <div className="landing-section-heading">
              <div><p className="landing-eyebrow"><span className="eyebrow-rule" /> A CLEARER REVIEW FLOW</p><h2 id="workflow-title">From policy to <em>proof.</em></h2></div>
              <p>One requirement at a time. Keep the source close to the conclusion.</p>
            </div>
            <div className="workflow-grid">
              {workflow.map(({ number, title, description, Icon }, index) => (
                <article className="workflow-card" key={number}>
                  <div className="workflow-card-top"><span>{number}</span><Icon size={20} strokeWidth={1.6} aria-hidden="true" />{index < workflow.length - 1 && <span className="workflow-connector" aria-hidden="true" />}</div>
                  <h3>{title}</h3><p>{description}</p>
                </article>
              ))}
            </div>
          </div>
        </section>

        <section className="landing-features-section" id="features" aria-labelledby="features-title">
          <div className="landing-section-wrap">
            <div className="landing-section-heading landing-feature-heading">
              <div><p className="landing-eyebrow"><span className="eyebrow-rule" /> BUILT FOR TRACEABLE REVIEW</p><h2 id="features-title">A better way to <em>read the fine print.</em></h2></div>
              <p>Retrieval, assessment and source mapping work together without hiding the underlying text.</p>
            </div>
            <div className="landing-feature-grid">
              {features.map(({ number, title, description, Icon, tone }) => (
                <article className={`landing-feature-card feature-${tone}`} key={number}>
                  <div className="feature-card-top"><span>{number}</span><span className="feature-icon"><Icon size={20} strokeWidth={1.65} aria-hidden="true" /></span></div>
                  <h3>{title}</h3><p>{description}</p><span className="feature-card-rule" />
                </article>
              ))}
            </div>
          </div>
        </section>

        <section className="landing-architecture-section" id="architecture" aria-labelledby="architecture-title">
          <div className="landing-section-wrap architecture-layout">
            <div className="architecture-copy">
              <p className="landing-eyebrow landing-eyebrow-light"><span className="eyebrow-rule" /> UNDER THE HOOD</p>
              <h2 id="architecture-title">A familiar stack. <em>A traceable path.</em></h2>
              <p>ClauseGuard keeps its existing retrieval architecture: local embeddings, PostgreSQL search, rank fusion and source-validated citations.</p>
              <div className="architecture-path" aria-label="Analysis path"><span>Source PDFs</span><ArrowRight size={14} /><span>Chunks + vectors</span><ArrowRight size={14} /><span>Evidence + review</span></div>
            </div>
            <div className="architecture-stack">
              <div className="architecture-stack-head"><span><GitBranch size={15} /> CLAUSEGUARD STACK</span><span>01 — 06</span></div>
              {architecture.map((item, index) => (
                <div className="architecture-row" key={item.label}><span className="architecture-index">0{index + 1}</span><span className="architecture-label">{item.label}</span><strong>{item.value}</strong></div>
              ))}
            </div>
          </div>
        </section>

        <section className="landing-transparency-section" aria-labelledby="transparency-title">
          <div className="landing-section-wrap transparency-layout">
            <div className="transparency-heading">
              <p className="landing-eyebrow"><span className="eyebrow-rule" /> CLEAR LIMITS, BETTER REVIEWS</p>
              <h2 id="transparency-title">AI can assist the review. <em>It cannot replace it.</em></h2>
              <p>ClauseGuard is a review aid, not legal advice. Findings should be checked against the complete agreement and approved by a qualified reviewer.</p>
            </div>
            <div className="transparency-list">
              <div><span><Check size={15} /></span><p><strong>Evidence is inspectable</strong><small>Citations retain document and page context; only validated mappings can be highlighted precisely.</small></p></div>
              <div><span><Check size={15} /></span><p><strong>Uncertainty stays visible</strong><small>Missing or ambiguous evidence should be reviewed, not mistaken for confirmed compliance.</small></p></div>
              <div><span className="transparency-warn"><CircleHelp size={15} /></span><p><strong>Scanned PDFs need preparation elsewhere</strong><small>Image-only PDFs are not supported by the current text extraction workflow.</small></p></div>
            </div>
          </div>
        </section>

        <section className="landing-final-cta" aria-labelledby="final-cta-title">
          <div className="landing-section-wrap final-cta-inner">
            <div className="final-cta-mark"><ShieldCheck size={23} /></div>
            <p className="landing-eyebrow landing-eyebrow-light"><span className="eyebrow-rule" /> START WITH THE SOURCE</p>
            <h2 id="final-cta-title">Make every finding <em>traceable.</em></h2>
            <p>Bring a policy and a vendor agreement into the workspace. Follow the evidence from requirement to review.</p>
            <Link className="landing-button landing-button-ivory" to="/app">Try ClauseGuard <ArrowRight size={16} /></Link>
          </div>
        </section>
      </main>

      <footer className="landing-footer">
        <div className="landing-section-wrap landing-footer-top">
          <div><Link to="/" className="landing-brand-link"><Brand light /></Link><p>Policy-led. Evidence-backed.</p></div>
          <div className="landing-footer-links"><a href="#how-it-works">How it works</a><a href="#features">Features</a><a href="#architecture">Architecture</a><a href={GITHUB_URL} target="_blank" rel="noreferrer">GitHub <ArrowUpRight size={12} /></a><Link to="/app">Open app <ArrowRight size={13} /></Link></div>
        </div>
        <div className="landing-section-wrap landing-footer-bottom"><span>© {new Date().getFullYear()} ClauseGuard</span><span>Review the evidence. Make the decision.</span></div>
      </footer>
    </div>
  );
}
