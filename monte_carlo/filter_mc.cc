// Independent Geant4 reference for the filter-stack model.
// Usage: filter_mc CONFIG OUTPUT THREADS SEED
// CONFIG lines: physics livermore|penelope|option4 / events N / spectrum FILE /
//   layer Z A DENSITY THICKNESS_MM / detector SRC_TO_STACK_MM SRC_TO_DET_MM WIDTH_MM
//   photons FILE  (float32 x y dirx diry dirz E_keV category of every stray photon leaving forward)
//   (1000 independent photons share each Geant4 event, to avoid reseeding costs)
//   xs Z A DENSITY  (print cross sections instead of transporting)
#include "G4RunManagerFactory.hh"
#include "G4MTRunManager.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "G4VUserActionInitialization.hh"
#include "G4UserSteppingAction.hh"
#include "G4UserTrackingAction.hh"
#include "G4UserRunAction.hh"
#include "G4UserStackingAction.hh"
#include "G4ClassificationOfNewTrack.hh"
#include "G4Run.hh"
#include "G4VModularPhysicsList.hh"
#include "G4EmLivermorePhysics.hh"
#include "G4EmPenelopePhysics.hh"
#include "G4EmStandardPhysics_option4.hh"
#include "G4EmParameters.hh"
#include "G4EmCalculator.hh"
#include "G4ProductionCutsTable.hh"
#include "G4ParticleGun.hh"
#include "G4Gamma.hh"
#include "G4Box.hh"
#include "G4LogicalVolume.hh"
#include "G4PVPlacement.hh"
#include "G4Material.hh"
#include "G4SystemOfUnits.hh"
#include "G4Step.hh"
#include "G4VProcess.hh"
#include "G4Event.hh"
#include "Randomize.hh"
#include <algorithm>
#include <cstdio>
#include <mutex>
#include <fstream>
#include <sstream>
#include <vector>

struct Layer { int z; double a, rho, t; };
struct Config {
  std::string physics = "livermore"; long events = 1000000;
  std::vector<double> energy, cdf; double halfBin = 0;
  std::vector<Layer> layers, xs; bool electrons = false; std::string photons; double src = 0, det = 0, width = 0;
} cfg;

enum Category { PRIMARY, COMPTON1, RAYLEIGH1, MULTIPLE, FLUOR, BREMS, NCAT };
constexpr int NA = 180, NE = 1500;           // 1 degree, 0.2 keV
constexpr double DE = 0.2;

class Tally : public G4Run {
public:
  std::vector<double> n = std::vector<double>(NCAT * NA * NE, 0.);
  void Merge(const G4Run* r) override {
    auto o = static_cast<const Tally*>(r);
    for (size_t i = 0; i < n.size(); ++i) n[i] += o->n[i];
    G4Run::Merge(r);
  }
};

class Detector : public G4VUserDetectorConstruction {
  G4VPhysicalVolume* Construct() override {
    auto vac = new G4Material("Vac", 1., 1.008 * g / mole, 1e-25 * g / cm3, kStateGas, 2.73 * kelvin, 3e-18 * pascal);
    double total = 0; for (auto& l : cfg.layers) total += l.t;
    auto world = new G4LogicalVolume(new G4Box("W", 3 * m, 3 * m, 3 * m), vac, "World");
    auto pv = new G4PVPlacement(nullptr, {}, world, "World", nullptr, false, 0);
    double z = 0; int i = 0;
    auto& list = cfg.xs.empty() ? cfg.layers : cfg.xs;
    for (auto& l : list) {
      auto mat = new G4Material("M" + std::to_string(i), l.z, l.a * g / mole, l.rho * g / cm3);
      double t = cfg.xs.empty() ? l.t : 1.;
      auto lv = new G4LogicalVolume(new G4Box("L", 1 * m, 1 * m, t / 2 * mm), mat, "Layer");
      new G4PVPlacement(nullptr, {0, 0, (z + t / 2) * mm}, lv, "Layer", world, false, i++);
      z += t;
    }
    return pv;
  }
};

class Gun : public G4VUserPrimaryGeneratorAction {
  G4ParticleGun gun{1};
  void GeneratePrimaries(G4Event* e) override { for (int i = 0; i < 1000; ++i) One(e); }
  void One(G4Event* e) {
    gun.SetParticleDefinition(G4Gamma::Gamma());
    size_t i = std::upper_bound(cfg.cdf.begin(), cfg.cdf.end(), G4UniformRand()) - cfg.cdf.begin();
    i = std::min(i, cfg.cdf.size() - 1);
    gun.SetParticleEnergy((cfg.energy[i] + (2 * G4UniformRand() - 1) * cfg.halfBin) * keV);
    G4ThreeVector dir(0, 0, 1);
    double z0 = -1e-3;
    if (cfg.det > 0) {
      z0 = -cfg.src;
      double cmin = cfg.det / std::sqrt(cfg.det * cfg.det + cfg.width * cfg.width / 2);
      double h = cfg.width / 2;
      do {
        double c = cmin + (1 - cmin) * G4UniformRand(), s = std::sqrt(1 - c * c), p = CLHEP::twopi * G4UniformRand();
        dir.set(s * std::cos(p), s * std::sin(p), c);
      } while (std::abs(dir.x() / dir.z() * cfg.det) > h || std::abs(dir.y() / dir.z() * cfg.det) > h);
    }
    gun.SetParticlePosition({0, 0, z0 * mm});
    gun.SetParticleMomentumDirection(dir);
    gun.GeneratePrimaryVertex(e);
  }
};

struct History { int compton = 0, rayleigh = 0; };
class Track : public G4UserTrackingAction {
public:
  History h;
  void PreUserTrackingAction(const G4Track*) override { h = {}; }
};
class RunAct : public G4UserRunAction { G4Run* GenerateRun() override { return new Tally; } };

std::FILE* photonFile = nullptr;
std::mutex photonMutex;

class Step : public G4UserSteppingAction {
  Track* t;
public:
  explicit Step(Track* x) : t(x) {}
  void UserSteppingAction(const G4Step* s) override {
    auto tr = s->GetTrack();
    if (tr->GetDefinition() != G4Gamma::Gamma()) return;
    auto post = s->GetPostStepPoint();
    auto proc = post->GetProcessDefinedStep();
    if (proc) {
      auto& n = proc->GetProcessName();
      if (n == "compt") ++t->h.compton; else if (n == "Rayl") ++t->h.rayleigh;
    }
    if (post->GetStepStatus() != fGeomBoundary) return;
    if (s->GetPreStepPoint()->GetPhysicalVolume()->GetName() == "World") return;
    if (post->GetPhysicalVolume()->GetName() != "World") return;
    tr->SetTrackStatus(fStopAndKill);
    auto d = post->GetMomentumDirection();
    int cat;
    if (tr->GetParentID() == 0) {
      int c = t->h.compton, r = t->h.rayleigh;
      cat = c + r == 0 ? PRIMARY : c + r > 1 ? MULTIPLE : c ? COMPTON1 : RAYLEIGH1;
    } else cat = tr->GetCreatorProcess()->GetProcessName() == "eBrem" ? BREMS : FLUOR;
    if (photonFile && cat != PRIMARY && d.z() > 0) {
      auto x = post->GetPosition();
      float record[7] = {float(x.x() / mm), float(x.y() / mm), float(d.x()), float(d.y()), float(d.z()),
                         float(post->GetKineticEnergy() / keV), float(cat)};
      std::lock_guard<std::mutex> lock(photonMutex);
      std::fwrite(record, sizeof(float), 7, photonFile);
    }
    if (cfg.det > 0) {
      if (d.z() <= 0) return;
      auto p = post->GetPosition(); double l = (cfg.det - cfg.src) - p.z() / mm;
      if (std::abs(p.x() + d.x() / d.z() * l) > cfg.width / 2 || std::abs(p.y() + d.y() / d.z() * l) > cfg.width / 2) return;
    }
    int a = std::min(NA - 1, int(std::acos(std::clamp(d.z(), -1., 1.)) / deg));
    int e = std::min(NE - 1, int(post->GetKineticEnergy() / keV / DE));
    static_cast<Tally*>(G4RunManager::GetRunManager()->GetNonConstCurrentRun())->n[(cat * NA + a) * NE + e] += 1;
  }
};

class Stack : public G4UserStackingAction {
  G4ClassificationOfNewTrack ClassifyNewTrack(const G4Track* t) override {
    return !cfg.electrons && t->GetDefinition() != G4Gamma::Gamma() ? fKill : fUrgent;
  }
};

class Actions : public G4VUserActionInitialization {
  void BuildForMaster() const override { SetUserAction(new RunAct); }
  void Build() const override {
    SetUserAction(new RunAct); SetUserAction(new Gun); SetUserAction(new Stack);
    auto t = new Track; SetUserAction(t); SetUserAction(new Step(t));
  }
};

int main(int argc, char** argv) {
  std::ifstream in(argv[1]); std::string line;
  while (std::getline(in, line)) {
    std::istringstream s(line); std::string k; s >> k;
    if (k == "physics") s >> cfg.physics;
    else if (k == "electrons") s >> cfg.electrons;
    else if (k == "events") s >> cfg.events;
    else if (k == "layer" ) { Layer l; s >> l.z >> l.a >> l.rho >> l.t; cfg.layers.push_back(l); }
    else if (k == "xs") { Layer l; s >> l.z >> l.a >> l.rho; l.t = 1; cfg.xs.push_back(l); }
    else if (k == "photons") s >> cfg.photons;
    else if (k == "detector") s >> cfg.src >> cfg.det >> cfg.width;
    else if (k == "spectrum") {
      std::string f; s >> f; std::ifstream sp(f); double e, n, sum = 0;
      while (sp >> e >> n) { cfg.energy.push_back(e); cfg.cdf.push_back(sum += n); }
      for (auto& c : cfg.cdf) c /= sum;
      if (cfg.energy.size() > 1) cfg.halfBin = (cfg.energy[1] - cfg.energy[0]) / 2;
    }
  }
  int threads = std::atoi(argv[3]);
  auto rm = G4RunManagerFactory::CreateRunManager(threads > 1 ? G4RunManagerType::MTOnly : G4RunManagerType::SerialOnly);
  rm->SetVerboseLevel(0);
  G4Random::setTheSeed(std::atol(argv[4]));
  rm->SetNumberOfThreads(threads);
  rm->SetUserInitialization(new Detector);
  auto pl = new G4VModularPhysicsList; pl->SetVerboseLevel(0);
  G4VPhysicsConstructor* em;
  if (cfg.physics == "penelope") em = new G4EmPenelopePhysics(0);
  else if (cfg.physics == "option4") em = new G4EmStandardPhysics_option4(0);
  else em = new G4EmLivermorePhysics(0);
  pl->RegisterPhysics(em);
  auto par = G4EmParameters::Instance();
  par->SetVerbose(0); par->SetFluo(true); par->SetAuger(false); par->SetPixe(false);
  par->SetDeexcitationIgnoreCut(true);
  pl->SetDefaultCutValue(1 * um);
  G4ProductionCutsTable::GetProductionCutsTable()->SetEnergyRange(250 * eV, 1 * GeV);
  rm->SetUserInitialization(pl);
  rm->SetUserInitialization(new Actions);
  rm->Initialize();
  std::ofstream out(argv[2]);
  if (!cfg.xs.empty()) {
    rm->BeamOn(0);
    G4EmCalculator calc; out << "Z E_keV phot compt Rayl\n";
    for (size_t i = 0; i < cfg.xs.size(); ++i) for (double e = 10; e <= 300; e += 2.5) {
      auto mat = G4Material::GetMaterial("M" + std::to_string(i)); out << cfg.xs[i].z << ' ' << e;
      for (auto p : {"phot", "compt", "Rayl"})
        out << ' ' << calc.ComputeCrossSectionPerVolume(e * keV, G4Gamma::Gamma(), p, mat) / mat->GetDensity() / (cm2 / g);
      out << '\n';
    }
  } else {
    if (!cfg.photons.empty()) photonFile = std::fopen(cfg.photons.c_str(), "wb");
    rm->BeamOn(cfg.events / 1000);
    if (photonFile) std::fclose(photonFile);
    auto run = static_cast<const Tally*>(rm->GetCurrentRun());
    out << "category angle_deg E_keV count\n";
    for (int c = 0; c < NCAT; ++c) for (int a = 0; a < NA; ++a) for (int e = 0; e < NE; ++e) {
      double v = run->n[(c * NA + a) * NE + e];
      if (v) out << c << ' ' << a << ' ' << (e + 0.5) * DE << ' ' << v << '\n';
    }
  }
  out.close(); delete rm;
}
