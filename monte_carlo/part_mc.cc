// Geant4 simulation of a scanned part between a point source and a flat panel.
// Usage: part_mc CONFIG OUTPUT SEED
// CONFIG lines: physics livermore|penelope / events N / spectrum FILE /
//   material NAME DENSITY N (Z A FRACTION)xN / panel DISTANCE_MM WIDTH_MM /
//   filter MATERIAL FRONT_MM THICKNESS_MM          (distance from the source)
//   part DISTANCE_MM ROTATION_DEG                  (center; turned about y)
//   box MATERIAL X Y Z DX DY DZ / ball MATERIAL X Y Z RADIUS  (in the part's axes)
// OUTPUT: float32 x y cos_theta E_keV origin for each photon reaching the panel that
// is not direct. origin = where it last scattered or was emitted: 1 filter before
// the part, 2 part, 3 filter after the part. OUTPUT.direct holds direct photon
// counts on a 125 x 125 panel grid.
#include "G4RunManagerFactory.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "G4VUserActionInitialization.hh"
#include "G4UserSteppingAction.hh"
#include "G4UserTrackingAction.hh"
#include "G4UserRunAction.hh"
#include "G4UserStackingAction.hh"
#include "G4ClassificationOfNewTrack.hh"
#include "G4VModularPhysicsList.hh"
#include "G4EmLivermorePhysics.hh"
#include "G4EmPenelopePhysics.hh"
#include "G4EmStandardPhysics_option4.hh"
#include "G4EmParameters.hh"
#include "G4ProductionCutsTable.hh"
#include "G4ParticleGun.hh"
#include "G4Gamma.hh"
#include "G4Box.hh"
#include "G4Orb.hh"
#include "G4Element.hh"
#include "G4Transform3D.hh"
#include <map>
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
#include <fstream>
#include <sstream>
#include <vector>


struct Shape { std::string material; double x, y, z, dx, dy, dz; bool ball; };
struct Filter { std::string material; double front, thickness; };
struct Config {
  std::string physics = "livermore"; long events = 1000000;
  std::vector<double> energy, cdf; double halfBin = 0;
  double panel = 900, width = 250, partDistance = 200, rotation = 0;
  std::vector<Shape> shapes; std::vector<Filter> filters;
  std::map<std::string, G4Material*> materials;
} cfg;

constexpr int GRID = 125;
std::vector<float> records;
std::vector<int> direct(GRID * GRID, 0);

class Detector : public G4VUserDetectorConstruction {
  G4VPhysicalVolume* Construct() override {
    auto vacuum = new G4Material("Vacuum", 1., 1.008 * g / mole, 1e-25 * g / cm3, kStateGas, 2.73 * kelvin, 3e-18 * pascal);
    auto world = new G4LogicalVolume(new G4Box("W", 1.5 * m, 1.5 * m, 1.5 * m), vacuum, "World");
    auto pv = new G4PVPlacement(nullptr, {}, world, "World", nullptr, false, 0);
    for (auto& f : cfg.filters) {
      auto lv = new G4LogicalVolume(new G4Box("F", 0.5 * m, 0.5 * m, f.thickness / 2 * mm), cfg.materials.at(f.material), "Filter");
      new G4PVPlacement(nullptr, {0, 0, (f.front + f.thickness / 2) * mm}, lv, f.front < cfg.partDistance ? "1" : "3", world, false, 0);
    }
    G4RotationMatrix turn; turn.rotateY(cfg.rotation * deg);
    for (auto& s : cfg.shapes) {
      G4VSolid* solid = s.ball ? static_cast<G4VSolid*>(new G4Orb("B", s.dx * mm))
                               : new G4Box("P", s.dx / 2 * mm, s.dy / 2 * mm, s.dz / 2 * mm);
      auto lv = new G4LogicalVolume(solid, cfg.materials.at(s.material), "Part");
      auto center = turn * G4ThreeVector(s.x * mm, s.y * mm, s.z * mm) + G4ThreeVector(0, 0, cfg.partDistance * mm);
      new G4PVPlacement(G4Transform3D(turn, center), lv, "2", world, false, 0, true);
    }
    auto panel = new G4LogicalVolume(new G4Box("D", cfg.width / 2 * mm, cfg.width / 2 * mm, 0.5 * mm), vacuum, "Panel");
    new G4PVPlacement(nullptr, {0, 0, (cfg.panel + 0.5) * mm}, panel, "Panel", world, false, 0);
    return pv;
  }
};

class Gun : public G4VUserPrimaryGeneratorAction {
  G4ParticleGun gun{1};
  void GeneratePrimaries(G4Event* e) override { for (int i = 0; i < 1000; ++i) One(e); }
  void One(G4Event* e) {
    size_t i = std::upper_bound(cfg.cdf.begin(), cfg.cdf.end(), G4UniformRand()) - cfg.cdf.begin();
    i = std::min(i, cfg.cdf.size() - 1);
    double h = cfg.width / 2, cmin = cfg.panel / std::sqrt(cfg.panel * cfg.panel + 2 * h * h);
    G4ThreeVector dir;
    do {
      double c = cmin + (1 - cmin) * G4UniformRand(), s = std::sqrt(1 - c * c), p = CLHEP::twopi * G4UniformRand();
      dir.set(s * std::cos(p), s * std::sin(p), c);
    } while (std::abs(dir.x() / dir.z() * cfg.panel) > h || std::abs(dir.y() / dir.z() * cfg.panel) > h);
    gun.SetParticleDefinition(G4Gamma::Gamma());
    gun.SetParticleEnergy((cfg.energy[i] + (2 * G4UniformRand() - 1) * cfg.halfBin) * keV);
    gun.SetParticlePosition({});
    gun.SetParticleMomentumDirection(dir);
    gun.GeneratePrimaryVertex(e);
  }
};

class Track : public G4UserTrackingAction {
public:
  int origin = 0;
  void PreUserTrackingAction(const G4Track* t) override {
    origin = t->GetParentID() == 0 ? 0 : t->GetVolume()->GetName()[0] - '0';
  }
};

class Step : public G4UserSteppingAction {
  Track* track;
public:
  explicit Step(Track* t) : track(t) {}
  void UserSteppingAction(const G4Step* s) override {
    auto t = s->GetTrack(); auto post = s->GetPostStepPoint();
    if (post->GetStepStatus() != fGeomBoundary) {
      auto process = post->GetProcessDefinedStep();
      if (process && (process->GetProcessName() == "compt" || process->GetProcessName() == "Rayl"))
        track->origin = s->GetPreStepPoint()->GetPhysicalVolume()->GetName()[0] - '0';
      return;
    }
    auto next = post->GetPhysicalVolume();
    if (!next || next->GetName() != "Panel") return;
    t->SetTrackStatus(fStopAndKill);
    auto d = post->GetMomentumDirection(); auto p = post->GetPosition();
    if (d.z() <= 0 || std::abs(p.z() / mm - cfg.panel) > 1e-3) return;
    if (track->origin == 0) {
      int i = std::clamp(int((p.x() / mm / cfg.width + 0.5) * GRID), 0, GRID - 1);
      int j = std::clamp(int((p.y() / mm / cfg.width + 0.5) * GRID), 0, GRID - 1);
      ++direct[j * GRID + i];
    } else for (double v : {p.x() / mm, p.y() / mm, d.z(), post->GetKineticEnergy() / keV, double(track->origin)})
      records.push_back(float(v));
  }
};

class Stack : public G4UserStackingAction {
  G4ClassificationOfNewTrack ClassifyNewTrack(const G4Track* t) override {
    return t->GetDefinition() != G4Gamma::Gamma() ? fKill : fUrgent;
  }
};

class Actions : public G4VUserActionInitialization {
  void Build() const override {
    SetUserAction(new Gun); SetUserAction(new Stack);
    auto t = new Track; SetUserAction(t); SetUserAction(new Step(t));
  }
};

int main(int, char** argv) {
  std::ifstream in(argv[1]); std::string line;
  while (std::getline(in, line)) {
    std::istringstream s(line); std::string k; s >> k;
    if (k == "physics") s >> cfg.physics;
    else if (k == "events") s >> cfg.events;
    else if (k == "panel") s >> cfg.panel >> cfg.width;
    else if (k == "part") s >> cfg.partDistance >> cfg.rotation;
    else if (k == "filter") { Filter f; s >> f.material >> f.front >> f.thickness; cfg.filters.push_back(f); }
    else if (k == "box") { Shape p{}; s >> p.material >> p.x >> p.y >> p.z >> p.dx >> p.dy >> p.dz; cfg.shapes.push_back(p); }
    else if (k == "ball") { Shape p{}; s >> p.material >> p.x >> p.y >> p.z >> p.dx; p.ball = true; cfg.shapes.push_back(p); }
    else if (k == "material") {
      std::string name; double density; int n; s >> name >> density >> n;
      auto m = new G4Material(name, density * g / cm3, n);
      for (int i = 0; i < n; ++i) {
        double z, a, fraction; s >> z >> a >> fraction; auto id = name + std::to_string(i);
        m->AddElement(new G4Element(id, id, z, a * g / mole), fraction);
      }
      cfg.materials[name] = m;
    } else if (k == "spectrum") {
      std::string f; s >> f; std::ifstream sp(f); double e, n, sum = 0;
      while (sp >> e >> n) { cfg.energy.push_back(e); cfg.cdf.push_back(sum += n); }
      for (auto& c : cfg.cdf) c /= sum;
      if (cfg.energy.size() > 1) cfg.halfBin = (cfg.energy[1] - cfg.energy[0]) / 2;
    }
  }
  auto rm = G4RunManagerFactory::CreateRunManager(G4RunManagerType::SerialOnly);
  rm->SetVerboseLevel(0);
  G4Random::setTheSeed(std::atol(argv[3]));
  rm->SetUserInitialization(new Detector);
  auto pl = new G4VModularPhysicsList; pl->SetVerboseLevel(0);
  if (cfg.physics == "penelope") pl->RegisterPhysics(new G4EmPenelopePhysics(0));
  else pl->RegisterPhysics(new G4EmLivermorePhysics(0));
  auto par = G4EmParameters::Instance();
  par->SetVerbose(0); par->SetFluo(true); par->SetAuger(false); par->SetPixe(false);
  par->SetDeexcitationIgnoreCut(true);
  pl->SetDefaultCutValue(1 * um);
  G4ProductionCutsTable::GetProductionCutsTable()->SetEnergyRange(250 * eV, 1 * GeV);
  rm->SetUserInitialization(pl);
  rm->SetUserInitialization(new Actions);
  rm->Initialize();
  rm->BeamOn(cfg.events / 1000);
  std::ofstream(argv[2], std::ios::binary).write(reinterpret_cast<char*>(records.data()), records.size() * sizeof(float));
  std::ofstream(std::string(argv[2]) + ".direct", std::ios::binary)
      .write(reinterpret_cast<char*>(direct.data()), direct.size() * sizeof(int));
  delete rm;
}
