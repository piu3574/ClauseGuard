import { useCallback, useEffect, useState } from "react";
import { Link, Navigate, Route, Routes } from "react-router-dom";
import AppShell from "./components/AppShell.jsx";
import { api } from "./services/api.js";
import DashboardPage from "./pages/DashboardPage.jsx";
import DocumentsPage from "./pages/DocumentsPage.jsx";
import HistoryPage from "./pages/HistoryPage.jsx";
import NewAnalysisPage from "./pages/NewAnalysisPage.jsx";
import AnalysisResultPage from "./pages/AnalysisResultPage.jsx";
import ComparisonPage from "./pages/ComparisonPage.jsx";
import PolicyAnalysisPage from "./pages/PolicyAnalysisPage.jsx";
import PolicyAnalysisDetailPage from "./pages/PolicyAnalysisDetailPage.jsx";
import LandingPage from "./pages/LandingPage.jsx";
import AnalysisComparisonPage from "./pages/AnalysisComparisonPage.jsx";
import { isPublicDemoReadOnly } from "./services/publicDemo.js";

export default function App() {
  return (
    <Routes>
      <Route path="/" element={<LandingPage />} />
      <Route path="/*" element={<WorkspaceApp />} />
    </Routes>
  );
}

function WorkspaceApp() {
  const [documents, setDocuments] = useState([]);
  const [documentsStatus, setDocumentsStatus] = useState("loading");
  const [documentsError, setDocumentsError] = useState("");
  const [analyses, setAnalyses] = useState([]);
  const [analysesStatus, setAnalysesStatus] = useState("loading");
  const [analysesError, setAnalysesError] = useState("");
  const [apiStatus, setApiStatus] = useState("checking");
  const buildReadOnly = import.meta.env.VITE_PUBLIC_DEMO_READ_ONLY;
  // Fail closed until the backend reports its mode; a public build flag also
  // keeps the UI read-only if it is temporarily connected to the wrong backend.
  const [readOnly, setReadOnly] = useState(true);

  const refreshDocuments = useCallback(async () => {
    setDocumentsStatus("loading");
    setDocumentsError("");
    try {
      const data = await api.listDocuments();
      if (!Array.isArray(data)) throw new Error("The documents endpoint returned an unexpected response.");
      setDocuments(data);
      setDocumentsStatus("ready");
      return data;
    } catch (error) {
      setDocumentsError(error.message);
      setDocumentsStatus("error");
      return null;
    }
  }, []);

  const refreshAnalyses = useCallback(async () => {
    setAnalysesStatus("loading");
    setAnalysesError("");
    try {
      const data = await api.listPolicyAnalyses();
      if (!Array.isArray(data)) throw new Error("The analysis history endpoint returned an unexpected response.");
      setAnalyses(data);
      setAnalysesStatus("ready");
      return data;
    } catch (error) {
      setAnalysesError(error.message);
      setAnalysesStatus("error");
      return null;
    }
  }, []);

  useEffect(() => {
    refreshDocuments();
    refreshAnalyses();
    api.health().then((health) => {
      setApiStatus("online");
      setReadOnly(isPublicDemoReadOnly(health?.public_demo_read_only, buildReadOnly));
    }).catch(() => setApiStatus("offline"));
  }, [refreshDocuments, refreshAnalyses]);

  const documentContext = {
    documents, documentsStatus, documentsError, refreshDocuments,
    analyses, analysesStatus, analysesError, refreshAnalyses,
    readOnly,
  };

  return (
    <Routes>
      <Route element={<AppShell apiStatus={apiStatus} documentContext={documentContext} readOnly={readOnly} />}>
        <Route path="app" element={<DashboardPage />} />
        <Route path="documents" element={<DocumentsPage />} />
        <Route path="analysis/new" element={readOnly ? <ReadOnlyActionNotice /> : <PolicyAnalysisPage />} />
        <Route path="analysis/requirement" element={readOnly ? <ReadOnlyActionNotice /> : <NewAnalysisPage />} />
        <Route path="analysis/result" element={readOnly ? <ReadOnlyActionNotice /> : <AnalysisResultPage />} />
        <Route path="analysis/batches/:analysisId" element={<PolicyAnalysisDetailPage />} />
        <Route path="analysis/batches/:analysisId/compare" element={<AnalysisComparisonPage />} />
        <Route path="analysis/batches/:analysisId/findings/:findingId" element={<ComparisonPage />} />
        <Route path="analysis/compare" element={<ComparisonPage />} />
        <Route path="history" element={<HistoryPage />} />
        <Route path="*" element={<Navigate to="/app" replace />} />
      </Route>
    </Routes>
  );
}

function ReadOnlyActionNotice() {
  return (
    <section className="page-stack" aria-labelledby="demo-read-only-heading">
      <p className="eyebrow">Public demo</p>
      <h1 id="demo-read-only-heading">Analysis creation is disabled</h1>
      <p>This demo is read-only. Browse the preloaded documents and saved analysis results instead.</p>
      <p><Link className="button button-primary" to="/history">View saved analyses</Link></p>
    </section>
  );
}
