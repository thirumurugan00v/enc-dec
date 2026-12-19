import { BrowserRouter, Route, Routes } from "react-router-dom";
import { Footer } from "./components/Footer";
import { Navbar } from "./components/Navbar";
import { useSystemStatus } from "./hooks/useSystemStatus";
import { useTheme } from "./hooks/useTheme";
import { AboutPage } from "./pages/AboutPage";
import { EvaluationPage } from "./pages/EvaluationPage";
import { HomePage } from "./pages/HomePage";
import { LanguagesPage } from "./pages/LanguagesPage";
import { ModelInfoPage } from "./pages/ModelInfoPage";
import { StudioPage } from "./pages/StudioPage";
import { TransformerLabPage } from "./pages/TransformerLabPage";

export default function App() {
  const { dark, toggle } = useTheme();
  const { health, error, refresh } = useSystemStatus();

  return (
    <BrowserRouter>
      <div className="flex min-h-screen flex-col bg-gradient-to-b from-slate-50 via-white to-slate-50 dark:from-slate-950 dark:via-slate-950 dark:to-slate-900">
        <Navbar
          dark={dark}
          onToggleTheme={toggle}
          health={health}
          healthError={error}
        />
        <main className="flex-1">
          <Routes>
            <Route
              path="/"
              element={<HomePage health={health} healthError={error} />}
            />
            <Route
              path="/studio"
              element={
                <StudioPage
                  health={health}
                  healthError={error}
                  onRefreshHealth={() => void refresh()}
                />
              }
            />
            <Route
              path="/lab"
              element={<TransformerLabPage health={health} healthError={error} />}
            />
            <Route path="/languages" element={<LanguagesPage />} />
            <Route path="/model" element={<ModelInfoPage />} />
            <Route path="/evaluation" element={<EvaluationPage />} />
            <Route path="/about" element={<AboutPage />} />
          </Routes>
        </main>
        <Footer />
      </div>
    </BrowserRouter>
  );
}
