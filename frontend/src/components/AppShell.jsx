import { NavLink, Outlet } from "react-router-dom";
import { Activity, Files, History, LayoutDashboard, Plus, ShieldCheck } from "lucide-react";

const navigation = [
  { to: "/app", label: "Overview", Icon: LayoutDashboard, end: true },
  { to: "/documents", label: "Documents", Icon: Files },
  { to: "/analysis/new", label: "New analysis", Icon: Plus, writeOnly: true },
  { to: "/history", label: "Analysis history", Icon: History },
];

export default function AppShell({ apiStatus, documentContext, readOnly = false }) {
  const visibleNavigation = navigation.filter((item) => !(readOnly && item.writeOnly));
  return (
    <div className="app-frame">
      <aside className="sidebar">
        <NavLink className="brand-lockup" to="/app" aria-label="ClauseGuard workspace overview">
          <span className="brand-mark"><ShieldCheck aria-hidden="true" size={22} /></span>
          <span className="brand-name">Clause<span>Guard</span></span>
        </NavLink>

        <div className="workspace-label">WORKSPACE</div>
        <nav className="primary-nav" aria-label="Primary navigation">
          {visibleNavigation.map(({ to, label, Icon, end }) => (
            <NavLink key={to} to={to} end={end} className={({ isActive }) => `nav-link${isActive ? " nav-link-active" : ""}`}>
              <Icon aria-hidden="true" size={18} strokeWidth={1.8} />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="connection-card">
            <span className={`connection-indicator connection-${apiStatus}`} />
            <div>
              <strong>API connection</strong>
              <span>{apiStatus === "online" ? "Connected" : apiStatus === "offline" ? "Unavailable" : "Checking"}</span>
            </div>
            <Activity aria-hidden="true" className="connection-icon" size={16} />
          </div>
          <div className="sidebar-footnote">Policy-led. Evidence-backed.</div>
        </div>
      </aside>

      <div className="main-column">
        <header className="mobile-header">
          <NavLink className="brand-lockup" to="/app" aria-label="ClauseGuard workspace overview">
            <span className="brand-mark"><ShieldCheck aria-hidden="true" size={20} /></span>
            <span className="brand-name">Clause<span>Guard</span></span>
          </NavLink>
          <nav aria-label="Mobile navigation" className="mobile-nav">
            {visibleNavigation.map(({ to, label, Icon, end }) => (
              <NavLink key={to} to={to} end={end} aria-label={label} title={label} className={({ isActive }) => `mobile-nav-link${isActive ? " mobile-nav-active" : ""}`}>
                <Icon aria-hidden="true" size={19} />
              </NavLink>
            ))}
          </nav>
        </header>
        <main className="workspace-main">
          <Outlet context={documentContext} />
        </main>
        <footer className="workspace-footer">
          <span>ClauseGuard</span>
          <span>Analysis is grounded in retrieved source evidence.</span>
        </footer>
      </div>
    </div>
  );
}
