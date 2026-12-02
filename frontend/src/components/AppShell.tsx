import { useEffect, useState } from "react";
import {
  Activity,
  Boxes,
  ChevronDown,
  CircleHelp,
  Command,
  GitCompareArrows,
  LayoutDashboard,
  Menu,
  Settings2,
  Sparkles,
  X,
} from "lucide-react";
import { NavLink, Outlet, useLocation } from "react-router-dom";
import { api } from "../api/client";

const navigation = [
  { to: "/", label: "Overview", icon: LayoutDashboard, end: true },
  { to: "/projects", label: "Projects", icon: Boxes },
  { to: "/datasets", label: "Datasets", icon: Command },
  { to: "/models", label: "Models", icon: Settings2 },
  { to: "/evaluations", label: "Evaluations", icon: Activity },
  { to: "/comparisons", label: "Comparisons", icon: GitCompareArrows },
];

function getPageTitle(path: string): string {
  if (path === "/") return "Workspace overview";
  if (path.startsWith("/projects/")) return "Project workspace";
  if (path === "/projects") return "Projects";
  if (path.startsWith("/datasets/")) return "Dataset details";
  if (path === "/datasets") return "Datasets";
  if (path === "/models") return "Model configurations";
  if (path.includes("/results")) return "Evaluation results";
  if (path.startsWith("/evaluations/")) return "Evaluation progress";
  if (path === "/evaluations") return "Evaluations";
  if (path.startsWith("/comparisons/")) return "Model comparison";
  if (path === "/comparisons") return "Comparisons";
  return "EvalSuite";
}

function BackendStatus() {
  const [healthy, setHealthy] = useState<boolean | null>(null);

  useEffect(() => {
    let active = true;
    const check = () => {
      void api
        .health()
        .then(() => active && setHealthy(true))
        .catch(() => active && setHealthy(false));
    };
    check();
    const interval = window.setInterval(check, 30_000);
    return () => {
      active = false;
      window.clearInterval(interval);
    };
  }, []);

  const label =
    healthy === null ? "Connecting" : healthy ? "API connected" : "API offline";
  return (
    <div className={`backend-indicator ${healthy ? "is-online" : ""}`}>
      <span className="backend-pulse" />
      {label}
    </div>
  );
}

function NavigationItems({ close }: { close?: () => void }) {
  return (
    <nav className="sidebar-nav" aria-label="Main navigation">
      <div className="nav-caption">Workspace</div>
      {navigation.map(({ to, label, icon: Icon, end }) => (
        <NavLink
          key={to}
          to={to}
          end={end}
          onClick={close}
          className={({ isActive }) =>
            `nav-item ${isActive ? "nav-item-active" : ""}`
          }
        >
          <Icon size={18} strokeWidth={1.8} />
          <span>{label}</span>
          {label === "Evaluations" && (
            <span className="nav-tag">RUN</span>
          )}
        </NavLink>
      ))}
    </nav>
  );
}

export function AppShell() {
  const location = useLocation();
  const [mobileOpen, setMobileOpen] = useState(false);
  const pageTitle = getPageTitle(location.pathname);

  useEffect(() => setMobileOpen(false), [location.pathname]);

  return (
    <div className="app-frame">
      <aside className="sidebar">
        <NavLink to="/" className="brand-lockup" aria-label="EvalSuite home">
          <span className="brand-mark">
            <Sparkles size={20} />
          </span>
          <span className="brand-name">
            Eval<span>Suite</span>
            <small>MODEL INTELLIGENCE</small>
          </span>
        </NavLink>

        <div className="workspace-switcher">
          <div className="workspace-avatar">ES</div>
          <div>
            <strong>EvalSuite</strong>
            <span>Workspace</span>
          </div>
          <ChevronDown size={15} />
        </div>

        <NavigationItems />

        <div className="sidebar-bottom">
          <div className="sidebar-note">
            <div className="note-icon">
              <CircleHelp size={17} />
            </div>
            <div>
              <strong>Need a hand?</strong>
              <span>Explore API docs</span>
            </div>
            <a href="/api/docs" target="_blank" rel="noreferrer" aria-label="Open API docs">
              ↗
            </a>
          </div>
          <div className="sidebar-version">
            <span>EvalSuite</span>
            <span>v0.1.0</span>
          </div>
        </div>
      </aside>

      <div className="main-column">
        <header className="topbar">
          <div className="mobile-brand">
            <button
              className="icon-button mobile-menu-button"
              aria-label={mobileOpen ? "Close navigation" : "Open navigation"}
              onClick={() => setMobileOpen((open) => !open)}
            >
              {mobileOpen ? <X size={20} /> : <Menu size={20} />}
            </button>
            <NavLink to="/" className="mobile-brand-name">
              <span className="brand-mark">
                <Sparkles size={17} />
              </span>
              EvalSuite
            </NavLink>
          </div>
          <div className="topbar-context">
            <span className="breadcrumb-muted">Workspace</span>
            <span className="breadcrumb-divider">/</span>
            <span className="breadcrumb-current">{pageTitle}</span>
          </div>
          <div className="topbar-actions">
            <BackendStatus />
            <span className="topbar-divider" />
            <div className="user-chip">
              <span className="user-avatar">AI</span>
              <span>Developer</span>
            </div>
          </div>
        </header>
        {mobileOpen && (
          <div className="mobile-nav">
            <NavigationItems close={() => setMobileOpen(false)} />
          </div>
        )}
        <main className="main-content">
          <Outlet />
        </main>
        <footer className="app-footer">
          <span>EvalSuite · LLM evaluation workspace</span>
          <span>Built for thoughtful model assessment</span>
        </footer>
      </div>
    </div>
  );
}
