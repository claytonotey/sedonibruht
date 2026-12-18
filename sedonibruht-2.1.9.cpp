// Sedonibruht 2.1.9. Sedenion orbit-density explorer, derived from Buddabruht 1.2.2.
// NVIDIA + images: nvcc -x cu -std=c++17 -O3 -arch=native -DUSE_IMAGE --forward-unknown-to-host-compiler -Xcompiler=-O3,-march=native,-pthread,-ffp-contract=fast sedonibruht-2.1.9.cpp -o sedonibruht $(pkg-config --cflags --libs sdl2 MagickWand)
// Run: ./sedonibruht --cuda [--cache-dir PATH] [--record-dir PATH]
// CUDA uses GPU-resident OpenGL presentation when the SDL renderer shares the
// same GPU. --host-display forces the portable staged path for comparison.
// --transfer-stats reports CUDA copy events and separate host API/wait costs.
// --self-test --cuda also validates retained replay/probes and contrast/audio
// kernels on the local GPU.
// CPU: g++ -std=c++17 -O3 -march=native -pthread -ffp-contract=fast sedonibruht-2.1.9.cpp -o sedonibruht $(pkg-config --cflags --libs sdl2)
// Scout only: g++ -std=c++17 -O3 -march=native -pthread -ffp-contract=fast -DSEDONIBRUHT_NO_SDL sedonibruht-2.1.9.cpp -o sedonibruht-scout && ./sedonibruht-scout --scout scout-run
// --scout DIR runs exact CPU exploration commands with on-demand previews and
// native whole-session replay. Type help; no SDL/window/audio service is needed.
// All storage defaults to the current working directory, with no fixed drive.
// --cache-dir PATH and --record-dir PATH override orbit-cache and MKV locations.
// The disk cache defaults to 8192 MiB; --disk-cache-mb 0 disables it.
// --record=false disables automatic video; navigation replay is independent.
// Restored bookmarks/replays preserve local paths, cache/generation budgets and recording choices.
// No working-directory change is needed; relative input paths retain meaning.
// Interactive rendering fits the drawable inside 900x900 at 20 Hz by default.
// --render-size native or WIDTHxHEIGHT and --fps HZ are local to this run.
// The preparing-view indicator keeps input live; sparse/frozen views can finish,
// and an eight-second deadline reveals the best available image on slower runs.
// Replay transport and movie capture begin after the first prepared image.
// OpenCL: add -DUSE_OPENCL -lOpenCL. For image sampling add -DUSE_IMAGE and MagickWand to pkg-config.
// For optional inferred depth add -DUSE_ONNX and libonnxruntime to pkg-config (nvcc: -forward-unknown-to-host-compiler).
// A supplied --depth-map uses white = near. Press Tab for controls.
// Dynamics: q' = ((q u) q) conjugate(u) + c, with unit u in span{1,e1,e8,e9,e10}.
// Flight: W/S forward/back, A/D strafe, Q/E down/up; Shift is 50x finer.
// View mode: left drag pans, right turns, middle/Ctrl-left rolls, wheel zooms.
// Backquote cycles navigation banks; Ctrl/Alt select axis pairs; Shift is fine.
// R switches View/Twist mode: right drag steers two direction axes; middle
// horizontal drag steers the third. The wheel changes strength.
// The live View/Twist panel and Navigation page have a draggable 0..90 degree
// strength slider, explicit 0/20 degree buttons and live direction feedback.
// Mode selects what the mouse edits; it never silently changes the dynamics.
// Drag the Navigation direction pad with left/right; its bars are component
// readouts. Middle horizontal drag turns the third direction.
// T/Y/U cycle measure/palette/color axis; Shift reverses. These also work in Tab menus.
// Ctrl+T/Y/U generate continuous measure / palette / color-axis recipes, saved in history.
// Ctrl+1..4 select banks; Alt+[ / Alt+] change twist strength in either mode.
// Ctrl+` / Ctrl+Alt+` cycle unit maps/signs; F selects a color knob, [ / ] adjust it.
// Ctrl+R runs the reverse-orbit effect; R alone switches View/Twist mode.
// 9/0 adjust q0's real part; Alt+9/0 adjust its imaginary magnitude.
// Ctrl+G toggles audio color; Ctrl+P toggles full projection. Ctrl+D never strafes.
// Ctrl+S / F12 save a dated screenshot. Ctrl+B cycles orbit-block render order;
// Shift reverses: relevant view, recent view, newest block, oldest block.
// Ctrl+B preserves timeline playback and confirms the order even with both HUDs hidden.
// Tab cycles Controls / Navigation / View. Space freezes the complete retained
// candidate population; edits to u or q0 then reclassify those same candidates.
// Ctrl+D bookmarks all parameters. Every gesture enters an atomic history file;
// history keeps the latest 2048 events, with disk writes batched off the UI thread.
// --restore sedonibruht-bookmarks.txt restores the latest bookmark's parameters;
// cached orbit bytes and live audio are not stored, so sampling starts afresh.
// --replay FILE --replay-rate 1 plays history/bookmarks/.replay with exact states.
// Ctrl+Space pauses; Ctrl+- / Ctrl+= halve/double replay speed. Tab holds time.
// Every interactive run records a dated whole-session .replay automatically.
// Ctrl+Shift+D starts/stops an additional replay clip, including its idle holds.
// --session-replay=false disables only the automatic whole-session recording.
// Navigation input takes over from replay; recording controls do not.
// Replay keeps local output paths/backend/cache/resolution and regenerates density.
//
// 2.1.8 fixes optional CUDA/OpenGL capability failure recovery: an attributable
// graphics error is consumed before a checked return to host staging. The
// compute device, streams and retained cache remain intact. Video recording
// starts with the first successfully captured frame, so aborted startup does
// not open an empty encoder stream. Existing 2.1.7 replays remain readable.
//
// 2.1.7 retains candidate points through running/frozen Twist edits and grid
// changes. Stale classifications are recomputed in the bounded replay chunk;
// CUDA fuses this work on the device without downloading the retained pool.
// Relevant order probes actual post-launch orbit visibility, with only a
// four-byte CUDA result per probe. Every non-oldest priority reserves one
// eighth of replay work for old pending blocks; moving previews include small
// archive chunks, and a busy archive does not block resident work.
// Non-Square trajectories admit short certified crossings and stop redundant
// exact FP32 cycles after the transient plus one cycle. This is a numerical
// recurrence observation, not a proof of real-arithmetic periodicity. Square
// admission, color recipes, and all five histogram channels are unchanged.
// Twist XY drags use one tangent-plane rotation per event; the direction pad
// has equal pixel gain on both axes. Middle horizontal drag turns the third
// direction. Zero-strength edits retain their direction and show a reminder.
// Existing 2.1.6 and earlier supported bookmarks/replays remain readable.
//
// 2.1.6 removes ordinary CUDA frame download/upload: presentation statistics
// and audio coloring execute on CUDA, and the accepted image enters SDL through
// a shared OpenGL pixel buffer. Screenshots read the displayed image on demand.
// Recording retains composed native-resolution capture and its bounded queue.
// Archive transfers use reusable pinned host spans and independent producer/
// display streams. Nonadaptive generation avoids unused feedback atomics and
// readbacks; unchanged sampling atlases remain on the device.
// Portable CPU/OpenCL/host-display paths, T/Y/U and navigation states remain.
// Existing 2.1.5 and earlier supported bookmarks/replays remain readable.
//
// 2.1.5 fixes frozen replay population loss: an empty rebuild prefix keeps its
// retained source, and repeated freeze requests no longer wait for that rebuild.
// --generation-mb-s 64 configures interactive generation pacing in MiB/s;
// 0 removes byte-rate pacing while retaining frame credits and bounded batches.
// This local setting is preserved on restore. Evictions are reported as blocks.
// Existing 2.1.4 and earlier supported bookmarks/replays remain readable.
//
// 2.1.4 cleanup: camera reset preserves the complete Twist orientation;
// hiding the live controls releases their pointer capture; screenshots wait
// for a presented view; OpenCL kernels use valid C 1.2 initialization.
// HUD statistics use whole-number FPS/MiB and whole-million orbit counts.
// Existing 2.1.3 and earlier supported bookmarks/replays remain readable.
//
// 2.1.9 ownership map (all implementation remains in this single file):
//   ExplorerSession       : canonical parameters and saved UI state
//   SessionController     : pure command/gesture application and change results
//   InputRouter           : SDL events and menu commands; bounded event processing
//   OrbitPipeline         : immutable frame publication, preview/refine scheduling
//   OrbitProducer         : retained candidate lifetime and generation credits
//   Projection            : exact once-per-view replay and bounded archive reads
//   OrbitBackend          : CPU / OpenCL / CUDA compute and device resources
//   storage_paths         : explicit local destinations and recording filenames
//   cpu_scout             : exact commands, bounded retained inputs, on-demand
//                           native previews, diagnostics, undo and replay
//   navigation_io::Journal: bounded exact history, complete bookmarks, atomic I/O
//   navigation_stream     : complete session/clip replay streams, indexed playback
//   AudioService / MovieRecorder / SdlDisplay: independent scoped service owners
// Interactive generation follows completed frames and a configurable record
// budget, defaulting to 64 MiB/s. --generation-mb-s changes this local limit.
// Headless benchmarks retain unrestricted generation and full backend batches.
#if !defined(_WIN32) && !defined(_FILE_OFFSET_BITS)
#define _FILE_OFFSET_BITS 64
#endif
#ifdef __CUDACC__
#define USE_CUDA 1
#include <cuda_runtime.h>
#ifndef SEDONIBRUHT_NO_SDL
#include <cuda_gl_interop.h>
#endif
#endif
#ifndef SEDONIBRUHT_NO_SDL
#define SDL_MAIN_HANDLED
#include <SDL2/SDL.h>
#else
// Shared gesture math uses SDL's stable modifier/button values. The scout
// build omits every window, microphone, event and video service.
enum { KMOD_SHIFT=0x0003, KMOD_CTRL=0x00c0, KMOD_ALT=0x0300,
       SDL_BUTTON_LEFT=1, SDL_BUTTON_MIDDLE=2, SDL_BUTTON_RIGHT=3 };
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <type_traits>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <exception>
#include <functional>
#include <filesystem>
#include <fstream>
#ifndef _WIN32
#include <sys/stat.h>
#endif
#include <system_error>
#include <cerrno>
#include <ctime>
#include <fcntl.h>
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <process.h>
#else
#include <unistd.h>
#include <pthread.h>
#include <signal.h>
#endif
#include <utility>
inline constexpr const char BRUHT_VERSION[] = "2.1.9";
#include <iomanip>
#include <iostream>
#include <limits>
#include <iterator>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <queue>
#ifdef USE_ONNX
#ifndef USE_IMAGE
#define USE_IMAGE 1
#endif
#if __has_include(<onnxruntime_c_api.h>)
#include <onnxruntime_c_api.h>
#else
#include <onnxruntime/onnxruntime_c_api.h>
#endif
#endif
#ifdef USE_IMAGE
#if __has_include(<MagickWand/MagickWand.h>)
#include <MagickWand/MagickWand.h>
#elif __has_include(<wand/MagickWand.h>)
#include <wand/MagickWand.h>
#else
#error "USE_IMAGE needs ImageMagick headers. Install imagemagick and pass pkg-config --cflags --libs MagickWand to the compiler."
#endif
#endif
#ifdef USE_OPENCL
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#endif

// Grid snapshots are immutable. Generation only sees the snapshot in its
// camera request; the display thread alone allocates, bins, colors and presents.
struct GridSize{
    const int width,height,count,shortSide;
    const double cameraOvalScalePerSpan;
    GridSize(int w,int h);
    static int checkedCount(int w,int h){
        if(w<1 || h<1 || int64_t(w)*h>std::numeric_limits<int>::max()/5)
            throw std::runtime_error("Unsupported histogram dimensions");
        return w*h;
    }
};
using GridPtr=std::shared_ptr<const GridSize>;
static GridPtr initialGrid(){static const auto g=std::make_shared<const GridSize>(900,900);return g;}
// Lossless clean-view screenshots. Reserve and write the same file handle so
// rapid captures (or another instance) cannot overwrite an existing image.
#ifndef SEDONIBRUHT_NO_SDL
namespace screenshot_capture {
static std::string save(const GridSize& grid,const std::vector<uint32_t>& pixels,
        std::chrono::system_clock::time_point now=std::chrono::system_clock::now()){
    if(grid.width<=0||grid.height<=0||grid.width>std::numeric_limits<int>::max()/4||
       pixels.size()!=size_t(grid.width)*size_t(grid.height))
        throw std::runtime_error("Screenshot has no complete displayed frame");
    using Surface=std::unique_ptr<SDL_Surface,decltype(&SDL_FreeSurface)>;
    Surface surface(SDL_CreateRGBSurfaceWithFormatFrom(const_cast<uint32_t*>(pixels.data()),
        grid.width,grid.height,32,grid.width*4,SDL_PIXELFORMAT_ARGB8888),SDL_FreeSurface);
    if(!surface)throw std::runtime_error(std::string("Screenshot surface: ")+SDL_GetError());
    const auto stamp=std::chrono::system_clock::to_time_t(now);std::tm date{};
#ifdef _WIN32
    if(localtime_s(&date,&stamp)!=0)throw std::runtime_error("Cannot obtain screenshot date");
#else
    if(!localtime_r(&stamp,&date))throw std::runtime_error("Cannot obtain screenshot date");
#endif
    char base[80];
    if(!std::strftime(base,sizeof(base),"sedonibruht_%Y-%m-%d_%H-%M-%S",&date))
        throw std::runtime_error("Cannot format screenshot date");
    const auto ticks=std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
    const auto millis=(ticks%1000+1000)%1000;
    std::ostringstream stem;stem<<base<<'_'<<std::setw(3)<<std::setfill('0')<<millis;
    std::string path;int fd=-1;
    for(unsigned suffix=0;suffix<10000;++suffix){
        path=stem.str()+(suffix?"-"+std::to_string(suffix):"")+".bmp";
#ifdef _WIN32
        fd=_open(path.c_str(),_O_WRONLY|_O_CREAT|_O_EXCL|_O_BINARY,_S_IREAD|_S_IWRITE);
#else
        fd=::open(path.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC,0666);
#endif
        if(fd>=0)break;
        if(errno!=EEXIST)throw std::runtime_error("Cannot save screenshot: "+std::string(std::strerror(errno)));
    }
    if(fd<0)throw std::runtime_error("Too many screenshots share this timestamp");
#ifdef _WIN32
    std::FILE* file=_fdopen(fd,"wb");
#else
    std::FILE* file=fdopen(fd,"wb");
#endif
    if(!file){
        const std::string error=std::strerror(errno);
#ifdef _WIN32
        _close(fd);
#else
        ::close(fd);
#endif
        std::remove(path.c_str());throw std::runtime_error("Screenshot file: "+error);
    }
    SDL_RWops* writer=SDL_RWFromFP(file,SDL_TRUE);
    if(!writer){
        const std::string error=SDL_GetError();std::fclose(file);std::remove(path.c_str());
        throw std::runtime_error("Screenshot writer: "+error);
    }
    // SDL owns writer and FILE from here, including on a failed save.
    if(SDL_SaveBMP_RW(surface.get(),writer,1)!=0){
        const std::string error=SDL_GetError();std::remove(path.c_str());
        throw std::runtime_error("Screenshot write: "+error);
    }
    return path;
}
}
#endif // SEDONIBRUHT_NO_SDL
static constexpr int AUDIO_COLUMNS=900;
static constexpr double PI=3.14159265358979323846;
static constexpr double DEPTH_MIN=-1.4,DEPTH_MAX=1.4;
using Clock=std::chrono::steady_clock;
static double milliseconds(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
// Nine octave-spaced groups of 12 MIDI-semitone matched STFT bins (MIDI 16..123).
// No recursively decimated banks: each note is independently measured from
// the same source ring; octaves are aggregated from identical note bins.
// Bass uses deliberately broad, overlapping pitches, not false semitone precision.
// All windows are trailing/causal; analysis hop rates vary by octave.
constexpr int OCTAVES=9, DFT_PER_OCTAVE=12;
constexpr int AUDIO_HISTORY=1<<18;
constexpr int NOTE_COUNT=OCTAVES*DFT_PER_OCTAVE;
constexpr int FIRST_MIDI=16;
constexpr int MAX_WINDOW=65536;
constexpr int SPEC_H=144;
// One 50 ms master cycle. Different octave rates are integer multiples of 20 Hz,
// and therefore every octave updates together at the start of each cycle.
// Integer substeps avoid drifting irrational/rounded hop schedules.
static constexpr std::array<int,OCTAVES> AUDIO_UPDATES_PER_MASTER = {{1,1,1,2,2,3,4,6,8}};
static constexpr int AUDIO_MASTER_HZ=20;
constexpr int audioMasterSubsteps(){
    int multiple=1;
    for(int updates:AUDIO_UPDATES_PER_MASTER) multiple=std::lcm(multiple,updates);
    return multiple;
}
static constexpr int AUDIO_SUBSTEPS=audioMasterSubsteps();
static constexpr int AUDIO_SCHEDULER_HZ=AUDIO_MASTER_HZ*AUDIO_SUBSTEPS;
static_assert(AUDIO_SUBSTEPS==24,"Unexpected audio scheduler cadence");

// Four live audio-analysis profiles. These modify analysis only: tile histograms
// and CPU/OpenCL orbit sampling remain untouched when a profile is changed.
enum class AudioPreset : int { Speech=0, Tonal=1, Percussive=2, Subbass=3 };
struct AudioProfile {
    const char* name;
    double cycles, minSeconds, maxSeconds;
    double minChirp, maxChirp; // chirp is total fractional frequency sweep
    double attack, release, bandAttack, bandRelease;
    double pitchSlop;
};
static const std::array<AudioProfile,4> AUDIO_PROFILES = {{
    //                    cycles   minT   maxT   chirpLo chirpHi attack release bAtk bRel slop
    {"Speech",          3.0,     0.052, 0.130, 0.004,  0.040, 0.75,  0.35,  0.72, 0.32, 1.4},
    {"Tonal music",     6.0,     0.070, 0.460, 0.001,  0.025, 0.48,  0.22,  0.48, 0.22, 0.8},
    {"Percussive music", 2.1,     0.055, 0.105, 0.015,  0.160, 0.95,  0.33,  0.94, 0.42, 1.8},
    {"Bass / subsonic", 5.0,     0.065, 0.800, 0.008,  0.190, 0.55,  0.16,  0.53, 0.18, 2.1},
}};
static const AudioProfile& profile(AudioPreset p) {
    return AUDIO_PROFILES[static_cast<int>(p)];
}

static const std::array<std::array<double,3>,9> OCTAVE_RGB={{
    {{1.00,0.15,0.15}}, {{1.00,0.48,0.08}}, {{0.95,0.90,0.10}},
    {{0.20,1.00,0.22}}, {{0.08,0.92,0.68}}, {{0.12,0.75,1.00}},
    {{0.20,0.35,1.00}}, {{0.67,0.25,1.00}}, {{1.00,0.24,0.76}}
}};

constexpr int AUDIO_MODES=8;
#ifndef SEDONIBRUHT_NO_SDL
class Microphone {
    // Capture and spectral analysis share the SDL/render thread. No callbacks
    // or extra audio libraries.  Analysis is independently scheduled by octave.
    std::vector<float> ring = std::vector<float>(AUDIO_HISTORY, 0.0f);
    uint64_t published=0;
    SDL_AudioDeviceID device=0;
    double rate=48000.0;
    struct Kernel {
        int length=0;
        double frequency=0.0, dcReal=0.0, dcImag=0.0;
        std::vector<float> real, imag;
    };
    std::array<std::array<Kernel,DFT_PER_OCTAVE>,OCTAVES> kernels;
    // These are genuinely sub-20-Hz projections, NOT pseudo-note values.
    // Consumer microphone electronics may suppress them regardless of DSP.
    static constexpr std::array<double,4> subFrequencies={{6.0,8.5,12.0,17.0}};
    std::array<Kernel,4> subKernels;
    std::array<double,OCTAVES> smooth{};
    std::array<double,NOTE_COUNT> noteSmooth{}, previousRaw{}, lastRaw{};
    std::array<uint64_t,OCTAVES> octaveLastSample{};
    AudioPreset preset=AudioPreset::Tonal;
    double bassSlop=profile(AudioPreset::Tonal).pitchSlop;
    double subSmooth=0.0;
    int longest=0;
    uint64_t lastAnalysis=0;
    uint64_t audioDrops=0;
    double queuedMsBeforeDrain=0.0;

    void makeKernel(Kernel& k,double frequency,double seconds,double chirpFraction) {
        k.length=std::clamp(int(std::ceil(seconds*rate)),256,MAX_WINDOW);
        k.frequency=frequency;
        longest=std::max(longest,k.length);
        k.real.resize(k.length);
        k.imag.resize(k.length);
        k.dcReal=k.dcImag=0.0;
        const double duration=double(k.length)/rate;
        const double slope=chirpFraction*frequency/duration;
        const double norm=4.0/(k.length-1); // approx 2 / sum Hann
        for (int j=0;j<k.length;++j) {
            const double t=(j-(k.length-1)*0.5)/rate;
            const double phase=2.0*PI*(frequency*t+0.5*slope*t*t);
            const double hann=0.5-0.5*std::cos(2.0*PI*j/(k.length-1));
            k.real[j]=float(norm*hann*std::cos(phase));
            k.imag[j]=float(-norm*hann*std::sin(phase));
            k.dcReal+=k.real[j];
            k.dcImag+=k.imag[j];
        }
    }

    void prepare() {
        const AudioProfile& p=profile(preset);
        longest=0;
        for (int octave=0;octave<OCTAVES;++octave) {
            for (int bin=0;bin<DFT_PER_OCTAVE;++bin) {
                const int midi=FIRST_MIDI+octave*12+bin;
                const double f=440.0*std::pow(2.0,(midi-69)/12.0);
                const double bass=std::clamp(std::log2(640.0/f)/5.0,0.0,1.0);
                const double seconds=std::clamp(p.cycles/f,p.minSeconds,p.maxSeconds);
                const double chirp=p.minChirp+(p.maxChirp-p.minChirp)*bass*bass;
                makeKernel(kernels[octave][bin],f,seconds,chirp);
            }
        }
        if (preset==AudioPreset::Subbass) {
            for (size_t i=0;i<subKernels.size();++i) {
                const double f=subFrequencies[i];
                const double seconds=std::clamp(5.0/f,0.30,0.95);
                makeKernel(subKernels[i],f,seconds,0.08);
            }
        } else {
            for (Kernel& k:subKernels) {k.real.clear();k.imag.clear();k.length=0;}
        }
        smooth.fill(0.0);
        noteSmooth.fill(0.0);
        previousRaw.fill(0.0);
        lastRaw.fill(0.0);
        octaveLastSample.fill(0);
        subSmooth=0.0;
        std::cout<<"Analysis preset: "<<p.name
                 <<" | longest window "<<longest/rate<<" s"
                 <<" | octave rates 20/20/20/40/40/60/80/120/160 Hz (20 Hz sync) | "
                 <<"bass pitch softness "<<bassSlop<<'\n';
        if(preset==AudioPreset::Subbass)
            std::cout<<"Sub-20 Hz bins: 6, 8.5, 12, 17 Hz. "
                     <<"Actual response depends on microphone hardware.\n";
    }

    // Direct DFT projection with DC rejection. The latter matters especially
    // for very-low-frequency bins with a finite, chirped window.
    double amplitude(const Kernel& k,const float* data,bool rejectDC) const {
        double re=0.0,im=0.0,mean=0.0;
        for(int j=0;j<k.length;++j) {
            re+=double(data[j])*k.real[j];
            im+=double(data[j])*k.imag[j];
            if(rejectDC) mean+=data[j];
        }
        if(rejectDC) {
            mean/=k.length;
            re-=mean*k.dcReal;
            im-=mean*k.dcImag;
        }
        return std::hypot(re,im);
    }

    double frequencyGain(double f) const {
        switch(preset) {
            case AudioPreset::Speech: {
                // Broad speech/formant emphasis, without claiming ASR.
                const double d=std::log2(f/950.0)/2.1;
                return 0.22+0.9*std::exp(-0.5*d*d);
            }
            case AudioPreset::Tonal:return 1.0;
            case AudioPreset::Percussive: {
                // Kick/low attack and upper transient articulation.
                const double low=std::log2(f/95.0)/1.25;
                const double hi=std::log2(f/4300.0)/1.65;
                return 0.53+0.48*std::exp(-0.5*low*low)
                           +0.60*std::exp(-0.5*hi*hi);
            }
            case AudioPreset::Subbass: {
                const double r=f/120.0;
                return 0.07+1.50/(1.0+r*r);
            }
        }
        return 1.0;
    }
public:
    Microphone()=default;
    ~Microphone(){close();}
    void close(){if(device){SDL_CloseAudioDevice(device);device=0;}}
    bool open(){
        SDL_AudioSpec wanted{},actual{};
        wanted.freq=48000;
        wanted.format=AUDIO_F32SYS;
        wanted.channels=1;
        wanted.samples=256; // ~5.3 ms device capture blocks, not 21 ms
        wanted.callback=nullptr;
        device=SDL_OpenAudioDevice(nullptr,SDL_TRUE,&wanted,&actual,
                                    SDL_AUDIO_ALLOW_FREQUENCY_CHANGE);
        if(!device){std::cerr<<"SDL microphone: "<<SDL_GetError()<<'\n';return false;}
        if(actual.format!=AUDIO_F32SYS||actual.channels!=1||actual.freq<=0){
            std::cerr<<"Unsupported microphone format\n";
            close();return false;
        }
        rate=actual.freq;
        prepare();
        SDL_PauseAudioDevice(device,0);
        std::cout<<"SDL microphone: default input | "<<rate
                 <<" Hz | capture block "<<actual.samples<<" samples ("
                 <<(1000.0*actual.samples/rate)<<" ms) | nine octave groups, 12 DFT bins each\n";
        return true;
    }
    double sampleRate()const{return rate;}
    double lastQueueMs()const{return queuedMsBeforeDrain;}
    uint64_t droppedQueues()const{return audioDrops;}
    double slop()const{return bassSlop;}
    double subsonicLevel()const{return subSmooth;}
    const char* presetName()const{return profile(preset).name;}
    int presetIndex()const{return static_cast<int>(preset);}
    void setPreset(int p) {
        p=((p%4)+4)%4;
        if(p==static_cast<int>(preset))return;
        preset=static_cast<AudioPreset>(p);
        bassSlop=profile(preset).pitchSlop;
        prepare(); // old ring samples and fractal histograms are preserved
    }
    void cyclePreset(){setPreset(presetIndex()+1);}
    void changeSlop(double amount){
        bassSlop=std::clamp(bassSlop+amount,0.0,3.5);
        std::cout<<"Bass pitch softness: "<<bassSlop<<'\n';
    }
    bool drain() {
        if(!device)return false;
        std::array<float,4096> chunk{};
        bool gotSamples=false;
        Uint32 bytes=SDL_GetQueuedAudioSize(device);
        queuedMsBeforeDrain = 1000.0*double(bytes)/(rate*sizeof(float));
        // Never let an old microphone backlog become seconds of visual latency.
        // SDL2 capture queues have no built-in upper bound. On a big stall,
        // drop stale input; the device immediately queues fresh capture.
        constexpr double maxQueueMs=200.0;
        if(queuedMsBeforeDrain > maxQueueMs){
            SDL_ClearQueuedAudio(device);
            ++audioDrops;
            // Invalidate history across the discontinuity. We prefer a short
            // spectral warmup to accidentally interpreting old sound as live.
            std::fill(ring.begin(),ring.end(),0.0f);
            published = 0;
            lastAnalysis = 0;
            octaveLastSample.fill(0);
            return false;
        }
        while(bytes>=sizeof(float)) {
            const Uint32 request=std::min<Uint32>(
                bytes-bytes%sizeof(float),
                static_cast<Uint32>(chunk.size()*sizeof(float)));
            const Uint32 received=SDL_DequeueAudio(device,chunk.data(),request);
            if(received<sizeof(float))break;
            const size_t count=received/sizeof(float);
            for(size_t i=0;i<count;++i) {
                ring[published&(AUDIO_HISTORY-1)]=chunk[i];
                ++published;
            }
            gotSamples=true;
            bytes=SDL_GetQueuedAudioSize(device);
        }
        return gotSamples;
    }
    // Called once per 1/480 s scheduler slot. Only bands due on this slot
    // are recalculated, but microphone data is drained on EVERY slot so even
    // long low-octave windows do not add capture-queue latency.
    // A synchronized full-octave update occurs every 24 slots (50 ms).
    bool analyzeTick(uint64_t masterSubstep,
                     std::array<double,OCTAVES>& out,
                     std::array<double,NOTE_COUNT>& notes){
        const bool fresh=drain();
        if(!fresh)return false;
        const uint64_t end=published;
        if(end==lastAnalysis||end<uint64_t(longest))return false;
        const int substep=int(masterSubstep % AUDIO_SUBSTEPS);
        std::array<bool,OCTAVES> due{};
        for(int octave=0;octave<OCTAVES;++octave){
            const int updates=AUDIO_UPDATES_PER_MASTER[octave];
            due[octave]=(substep % (AUDIO_SUBSTEPS/updates))==0;
        }
        if(std::none_of(due.begin(),due.end(),[](bool x){return x;})) return false;
        lastAnalysis=end;
        const AudioProfile& p=profile(preset);
        // The device ring carries the original microphone sample rate. The
        // analysis cadence changes, not the sampling rate of the audio stream.
        std::vector<float> samples(longest);
        const uint64_t begin=end-longest;
        for(int i=0;i<longest;++i)
            samples[i]=ring[(begin+uint64_t(i))&(AUDIO_HISTORY-1)];

        // First update raw values of EVERY due octave. This keeps smoothing
        // consistent at 20 Hz synchronization points even across octave edges.
        for(int octave=0;octave<OCTAVES;++octave)if(due[octave]){
            for(int bin=0;bin<DFT_PER_OCTAVE;++bin){
                const int n=octave*DFT_PER_OCTAVE+bin;
                const Kernel& k=kernels[octave][bin];
                const float* data=samples.data()+(longest-k.length);
                const double signal=std::max(0.0,amplitude(k,data,false)-0.00008);
                double v=std::clamp(std::sqrt(signal/(0.02+signal)),0.0,1.0);
                v*=frequencyGain(k.frequency);
                if(preset==AudioPreset::Percussive){
                    const double flux=std::max(0.0,v-previousRaw[n]);
                    // Positive spectral flux is measured at each band's
                    // actual hop instead of assuming 50 ms for all bins.
                    lastRaw[n]=std::clamp(0.22*v+2.6*flux,0.0,1.0);
                } else lastRaw[n]=std::clamp(v,0.0,1.0);
                previousRaw[n]=v;
            }
        }
        for(int octave=0;octave<OCTAVES;++octave)if(due[octave]){
            const int updates=AUDIO_UPDATES_PER_MASTER[octave];
            // Use observed audio sample timestamps, not a nominal fixed hop;
            // missed scheduler deadlines then preserve attack/release time.
            const uint64_t prior=octaveLastSample[octave];
            const double hopSeconds=prior && end>prior
                ? double(end-prior)/rate : 0.05/double(updates);
            const double intervalUnits=std::clamp(hopSeconds/0.05,0.0,6.0);
            octaveLastSample[octave]=end;
            for(int bin=0;bin<DFT_PER_OCTAVE;++bin){
                const int n=octave*DFT_PER_OCTAVE+bin;
                const double f=kernels[octave][bin].frequency;
                const double bass=std::clamp(std::log2(500.0/f)/4.7,0.0,1.0);
                double sigma=0.30+bassSlop*2.15*bass*bass;
                if(preset==AudioPreset::Speech)sigma=std::max(sigma,2.3);
                if(preset==AudioPreset::Percussive)sigma=std::max(sigma,2.8);
                const int radius=std::min(20,int(std::ceil(3.0*sigma)));
                double sum=0.0,normalizer=0.0;
                for(int d=-radius;d<=radius;++d){
                    const int k=n+d;
                    if(k<0||k>=NOTE_COUNT)continue;
                    const double w=std::exp(-0.5*std::pow(d/sigma,2));
                    sum+=w*lastRaw[k];normalizer+=w;
                }
                const double blurred=normalizer>0?sum/normalizer:lastRaw[n];
                // Retain the original 50-ms envelope time constants even when
                // an octave is updated 2, 3, 4, 6 or 8 times more often.
                const double base=blurred>noteSmooth[n]?p.attack:p.release;
                const double a=1.0-std::pow(1.0-base,intervalUnits);
                noteSmooth[n]=(1.0-a)*noteSmooth[n]+a*blurred;
            }
            double power=0.0;
            for(int bin=0;bin<DFT_PER_OCTAVE;++bin){
                const int n=octave*DFT_PER_OCTAVE+bin;
                notes[n]=noteSmooth[n];
                power+=noteSmooth[n]*noteSmooth[n];
            }
            const double level=std::sqrt(power/DFT_PER_OCTAVE);
            const double base=level>smooth[octave]?p.bandAttack:p.bandRelease;
            const double a=1.0-std::pow(1.0-base,intervalUnits);
            smooth[octave]=(1.0-a)*smooth[octave]+a*level;
        }
        // Publish complete arrays, holding last-calculated values for bands
        // whose lower-rate update was not due on this scheduler slot.
        for(int n=0;n<NOTE_COUNT;++n)notes[n]=noteSmooth[n];
        for(int octave=0;octave<OCTAVES;++octave)out[octave]=smooth[octave];
        if(preset==AudioPreset::Subbass){
            if(due[0]){
                double power=0.0;
                for(const Kernel& k:subKernels){
                    const float* data=samples.data()+(longest-k.length);
                    const double signal=std::max(0.0,amplitude(k,data,true)-0.0001);
                    const double v=std::sqrt(signal/(0.02+signal));
                    power+=v*v;
                }
                const double rawSub=std::sqrt(power/subKernels.size());
                const double a=rawSub>subSmooth?0.5:0.16;
                subSmooth=(1.0-a)*subSmooth+a*rawSub;
            }
            out[0]=std::clamp(0.67*out[0]+0.58*subSmooth,0.0,1.0);
        }
        return true;
    }

};

// Owns capture and analysis; destruction joins the worker before closing the
// microphone. Snapshot publication does not expose microphone internals.
class AudioService {
public:
    struct Snapshot {
        std::array<double,OCTAVES> bands{};
        std::array<double,NOTE_COUNT> notes{};
        uint64_t sequence=0,historySequence=0,overflows=0;
        double queueMs=0.0,dspMs=0.0;
        Clock::time_point completed=Clock::now();
    };
    struct Settings {std::string profileName;int profileIndex=0;double slop=0.;};
private:
    Microphone microphone;
    mutable std::mutex microphoneMutex,snapshotMutex;
    Snapshot snapshot;
    std::string workerError;
    std::atomic<bool> running{false};
    std::thread worker;
    void failed(const char* message)noexcept{
        running.store(false,std::memory_order_relaxed);
        try{std::lock_guard<std::mutex> lock(snapshotMutex);workerError=message;}catch(...){}
        std::fprintf(stderr,"Audio worker stopped: %s\n",message);
    }
    void analyze()noexcept{
        try{
            // Preserve the original phase-locked scheduler: 24 substeps per
            // 50 ms, with all nine octaves refreshed together at phase zero.
            const auto epoch=Clock::now();
            const auto timeOf=[&](uint64_t tick){
                return epoch+std::chrono::duration_cast<Clock::duration>(
                    std::chrono::duration<double>(double(tick)/AUDIO_SCHEDULER_HZ));
            };
            uint64_t tick=0;
            while(running.load(std::memory_order_relaxed)){
                std::this_thread::sleep_until(timeOf(tick));
                if(!running.load(std::memory_order_relaxed))break;
                const auto start=Clock::now();
                const bool masterBoundary=(tick%AUDIO_SUBSTEPS)==0;
                std::array<double,OCTAVES> bands{};
                std::array<double,NOTE_COUNT> notes{};
                bool ready=false;
                double queueMs=0.0;uint64_t overflows=0;
                {
                    std::lock_guard<std::mutex> lock(microphoneMutex);
                    ready=microphone.analyzeTick(tick%AUDIO_SUBSTEPS,bands,notes);
                    queueMs=microphone.lastQueueMs();
                    overflows=microphone.droppedQueues();
                }
                const auto completed=Clock::now();
                const double dspMs=std::chrono::duration<double,std::milli>(completed-start).count();
                {
                    std::lock_guard<std::mutex> lock(snapshotMutex);
                    if(ready){
                        snapshot.bands=bands;snapshot.notes=notes;
                        ++snapshot.sequence;
                        if(masterBoundary)++snapshot.historySequence;
                        snapshot.completed=completed;snapshot.dspMs=dspMs;
                    }
                    snapshot.queueMs=queueMs;snapshot.overflows=overflows;
                }
                ++tick;
                // Skip missed deadlines without replaying stale spectra, while
                // retaining the absolute 50 ms phase of the analysis lattice.
                const auto overdue=Clock::now()-epoch;
                if(overdue>Clock::duration::zero()){
                    const uint64_t earliest=uint64_t(std::chrono::duration_cast<
                        std::chrono::duration<double>>(overdue).count()*AUDIO_SCHEDULER_HZ)+1;
                    tick=std::max(tick,earliest);
                }
            }
        }catch(const std::exception& e){failed(e.what());}
        catch(...){failed("unknown exception");}
        running.store(false,std::memory_order_relaxed);
    }
public:
    AudioService()=default;
    explicit AudioService(bool captureAvailable){start(captureAvailable);}
    AudioService(const AudioService&)=delete;AudioService& operator=(const AudioService&)=delete;
    ~AudioService(){stop();}
    // Lifecycle calls belong to the owner/UI thread. Configuration and latest()
    // are safe while analysis runs. A failed/finished worker can be restarted.
    bool start(bool captureAvailable=true){
        stop();
        {std::lock_guard<std::mutex> lock(snapshotMutex);snapshot=Snapshot{};workerError.clear();}
        if(!captureAvailable)return false;
        try{
            {std::lock_guard<std::mutex> lock(microphoneMutex);if(!microphone.open())return false;}
            running.store(true,std::memory_order_relaxed);
            worker=std::thread([this]{analyze();});
            return true;
        }catch(...){
            running.store(false,std::memory_order_relaxed);
            std::lock_guard<std::mutex> lock(microphoneMutex);microphone.close();throw;
        }
    }
    void stop()noexcept{
        running.store(false,std::memory_order_relaxed);
        if(worker.joinable())worker.join();
        std::lock_guard<std::mutex> lock(microphoneMutex);microphone.close();
    }
    bool stopped()const{return !running.load(std::memory_order_relaxed);}
    Snapshot latest()const{std::lock_guard<std::mutex> lock(snapshotMutex);return snapshot;}
    std::string error()const{std::lock_guard<std::mutex> lock(snapshotMutex);return workerError;}
    Settings settings()const{
        std::lock_guard<std::mutex> lock(microphoneMutex);
        return {microphone.presetName(),microphone.presetIndex(),microphone.slop()};
    }
    std::string profileName()const{return settings().profileName;}
    double slop()const{std::lock_guard<std::mutex> lock(microphoneMutex);return microphone.slop();}
    void changeSlop(double amount){std::lock_guard<std::mutex> lock(microphoneMutex);microphone.changeSlop(amount);}
    void setSlop(double value){std::lock_guard<std::mutex> lock(microphoneMutex);microphone.changeSlop(value-microphone.slop());}
    void setProfile(int index){std::lock_guard<std::mutex> lock(microphoneMutex);microphone.setPreset(index);}
    bool setProfile(const std::string& name){
        std::lock_guard<std::mutex> lock(microphoneMutex);
        for(int k=0;k<4;++k)if(name==profile(AudioPreset(k)).name){microphone.setPreset(k);return true;}
        return false;
    }
};

#endif // SEDONIBRUHT_NO_SDL
struct AudioVisual {
    bool enabled=false, color=false, showSpectrogram=true, showNotes=true;
    int mode=0;
    std::array<double,OCTAVES> bands{};
    std::array<double,NOTE_COUNT> notes{};
    std::array<double,12> chroma{};
    std::array<std::array<double,3>,3> mixing{};
    std::array<std::array<float,AUDIO_COLUMNS>,OCTAVES> history{};
    std::array<std::array<float,AUDIO_COLUMNS>,NOTE_COUNT> noteHistory{};
    std::array<double,3> sourceEnergy{};
    double pitchHue=0, pitchStrength=0, overall=0, octaveHue=0;
    int dominantMidi=0;
    int column=0;
    AudioVisual(){updateMixing();}
    void updateMixing() {
        for (auto& row:mixing) row={0,0,0};
        sourceEnergy={};
        chroma={};
        double total=0, pitchX=0, pitchY=0, octaveSum=0, best=-1;
        for (int b=0;b<OCTAVES;++b) {
            int source=b/3;
            sourceEnergy[source]+=bands[b]/3.0;
            for (int c=0;c<3;++c)
                mixing[source][c]+=bands[b]*OCTAVE_RGB[b][c]/3.0;
        }
        for (int n=0;n<NOTE_COUNT;++n) {
            const int midi=FIRST_MIDI+n;
            // Compress harmonic dominance; no per-note automatic gain
            // so the octave boundaries cannot jump in level.
            const double v=notes[n]*notes[n];
            const int pc=midi%12;
            chroma[pc]+=v;
            total+=v;
            octaveSum+=double(n/12)*v;
            if (v>best) {best=v; dominantMidi=midi;}
        }
        for (int pc=0;pc<12;++pc) {
            const double a=2.0*PI*pc/12.0;
            pitchX+=chroma[pc]*std::cos(a);
            pitchY+=chroma[pc]*std::sin(a);
        }
        pitchHue=std::fmod(std::atan2(pitchY,pitchX)/(2.0*PI)+1.0,1.0);
        pitchStrength=total>1e-10? std::clamp(std::hypot(pitchX,pitchY)/total,0.0,1.0):0.0;
        octaveHue=total>1e-10? std::clamp(octaveSum/total/9.0,0.0,1.0):0.0;
        overall=std::clamp(std::sqrt(total/NOTE_COUNT),0.0,1.0);
    }
    void setLevels(const std::array<double,OCTAVES>& data,
                   const std::array<double,NOTE_COUNT>& noteData) {
        bands=data;
        notes=noteData;
        updateMixing();
    }
    void push(const std::array<double,OCTAVES>& data,
              const std::array<double,NOTE_COUNT>& noteData) {
        bands=data;
        notes=noteData;
        for (int b=0;b<OCTAVES;++b) history[b][column]=float(data[b]);
        for (int n=0;n<NOTE_COUNT;++n) noteHistory[n][column]=float(notes[n]);
        column=(column+1)%AUDIO_COLUMNS;
        updateMixing();
    }
};

static std::array<double,3> hsv(double h,double s,double v) {
    h=h-std::floor(h);
    s=std::clamp(s,0.0,1.0);
    v=std::clamp(v,0.0,1.0);
    const double hh=h*6.0;
    const double c=v*s;
    const double x=c*(1.0-std::abs(std::fmod(hh,2.0)-1.0));
    const double m=v-c;
    std::array<double,3> rgb{};
    switch(int(hh)%6) {
        case 0: rgb={c,x,0}; break;
        case 1: rgb={x,c,0}; break;
        case 2: rgb={0,c,x}; break;
        case 3: rgb={0,x,c}; break;
        case 4: rgb={x,0,c}; break;
        default:rgb={c,0,x}; break;
    }
    for(double& a:rgb) a+=m;
    return rgb;
}

static void makeSpectrogram(const AudioVisual& audio,std::vector<uint32_t>& pixels) {
    pixels.resize(size_t(AUDIO_COLUMNS)*SPEC_H);
    for (int y=0;y<SPEC_H;++y) {
        const int index=audio.showNotes
            ? std::clamp((SPEC_H-1-y)*NOTE_COUNT/SPEC_H,0,NOTE_COUNT-1)
            : std::clamp((SPEC_H-1-y)*OCTAVES/SPEC_H,0,OCTAVES-1);
        const int octave=audio.showNotes?index/12:index;
        for (int x=0;x<AUDIO_COLUMNS;++x) {
            const int idx=(audio.column+x)%AUDIO_COLUMNS;
            const double power=audio.showNotes
                ? audio.noteHistory[index][idx] : audio.history[index][idx];
            const double v=std::pow(power,0.8);
            const auto color=audio.showNotes
                ? hsv(((FIRST_MIDI+index)%12)/12.0,0.90,v)
                : std::array<double,3>{{v*OCTAVE_RGB[octave][0],v*OCTAVE_RGB[octave][1],v*OCTAVE_RGB[octave][2]}};
            auto chan=[&](int c){return uint32_t(std::clamp(
                (0.012+0.988*color[c])*255.0,0.0,255.0));};
            pixels[size_t(y)*AUDIO_COLUMNS+x]=0xff000000u |
                (chan(0)<<16)|(chan(1)<<8)|chan(2);
        }
    }
}



constexpr int dimension=16;
struct Sedenion {
    double v[dimension]{};
    Sedenion operator+(const Sedenion& other) const {
        Sedenion result;
        for(int i=0;i<dimension;++i)result.v[i]=v[i]+other.v[i];
        return result;
    }
    Sedenion operator-(const Sedenion& other) const {
        Sedenion result;
        for(int i=0;i<dimension;++i)result.v[i]=v[i]-other.v[i];
        return result;
    }
    Sedenion operator*(double scale) const {
        Sedenion result;
        for(int i=0;i<dimension;++i)result.v[i]=v[i]*scale;
        return result;
    }
};
struct SeedPoint {float v[dimension];};

// Signed basis automorphisms of the octonion subalgebra, extended by
// (a,b) -> (T(a),T(b)) to the sedenions. Verify the entire 16x16 table.
// Convention: (a,b)(c,d)=(ac-conj(d)b, da+b conj(c)).
static int cdSign(int i,int j,int n=16){
    if(n==1)return 1;
    const int h=n/2;
    if(i<h && j<h)return cdSign(i,j,h);
    if(i<h)return cdSign(j-h,i,h);
    if(j<h)return (j?-1:1)*cdSign(i-h,j,h);
    return (j==h?-1:1)*cdSign(j-h,i-h,h);
}
struct UnitMap {
    std::array<int,16> p{},sign{};
    Sedenion apply(const Sedenion& q,bool inverse=false)const{
        Sedenion out{};
        for(int i=0;i<16;++i){
            if(inverse)out.v[i]=sign[i]*q.v[p[i]];
            else out.v[p[i]]=sign[i]*q.v[i];
        }
        return out;
    }
    bool valid()const{
        std::array<bool,16> seen{};
        for(int i=0;i<16;++i){if(p[i]<0||p[i]>=16||seen[p[i]]||std::abs(sign[i])!=1)return false;seen[p[i]]=true;}
        if(p[0]!=0||sign[0]!=1)return false;
        for(int i=0;i<16;++i)for(int j=0;j<16;++j)
            if(p[i^j]!=(p[i]^p[j]) || cdSign(i,j)*sign[i^j]!=sign[i]*sign[j]*cdSign(p[i],p[j]))return false;
        return true;
    }
};
static std::vector<UnitMap> algebraUnitMaps(){
    std::vector<UnitMap> maps;
    // All 168 incidence permutations of the Fano plane; all eight sign
    // assignments on independent generators, with the doubling-unit sign.
    for(int a=1;a<8;++a)for(int b=1;b<8;++b)if(a!=b)
    for(int c=1;c<8;++c)if(c!=a&&c!=b&&c!=(a^b))
    for(int mask=0;mask<16;++mask){
        UnitMap t; t.sign[0]=1;
        const int g[]={1,2,4,8}, image[]={a,b,c,8};
        for(int k=0;k<4;++k){
            const int h=g[k];t.p[h]=image[k];t.sign[h]=(mask&(1<<k))?-1:1;
            for(int j=1;j<h;++j){
                t.p[h^j]=t.p[j]^t.p[h];
                t.sign[h^j]=cdSign(j,h)*t.sign[j]*t.sign[h]*cdSign(t.p[j],t.p[h]);
            }
        }
        if(t.valid())maps.push_back(t);
    }
    if(maps.size()!=2688)throw std::runtime_error("Incomplete signed unit automorphism table");
    return maps;
}

static double dot(const Sedenion& x,const Sedenion& y){
    double sum=0;
    for(int i=0;i<dimension;++i)sum+=x.v[i]*y.v[i];
    return sum;
}
static double imaginaryNorm2(const Sedenion& q){
    double sum=0;
    for(int i=1;i<dimension;++i)sum+=q.v[i]*q.v[i];
    return sum;
}
static Sedenion basisUnit(int i){Sedenion q{};q.v[i]=1;return q;}
static Sedenion unit(const Sedenion& q){return q*(1/std::sqrt(dot(q,q)));}
// Every Cayley-Dickson element satisfies q^2 = 2 Re(q) q - |q|^2.
// Evaluating its scalar part separately avoids subtracting nearly equal norms.
// The adaptive proposal may estimate its sampling weights in FP64. Stored
// orbit generation/replay exclusively use the immutable FP32 dynamics plan.
static Sedenion proposalSquareStep(const Sedenion& q,const Sedenion& c){
    Sedenion next;
    next.v[0]=q.v[0]*q.v[0]-imaginaryNorm2(q)+c.v[0];
    const double twice=2*q.v[0];
    for(int i=1;i<dimension;++i)next.v[i]=twice*q.v[i]+c.v[i];
    return next;
}
// DYNAMICS-MATH-BEGIN
// A DynamicsPlan is an immutable numerical choice for one cache epoch. Every
// backend uses FP32/FMA for generation and replay; camera projection is separate.
#ifdef __CUDACC__
#define BRUHT_DYN __host__ __device__ __forceinline__
#else
#define BRUHT_DYN inline
#endif
enum class DynamicsKernel : uint32_t { Square=0, Sandwich=1, ComplexTensor=2 };
enum class DynamicsPrecision : uint32_t { FP32=0 };
struct DynamicsPlan {
    SeedPoint u{{1.f}};
    DynamicsKernel kernel=DynamicsKernel::Square;
    DynamicsPrecision precision=DynamicsPrecision::FP32;
    int dimension=16, family=0;
    uint32_t supportMask=0xffffu;
    float lowerGrowth=1.f, fullLowerGrowth=1.f, tensorScale=1.f;
};
static const char* dynamicsKernelName(const DynamicsPlan& p){
    return p.kernel==DynamicsKernel::Square?"square":p.kernel==DynamicsKernel::ComplexTensor?"tensor":"sandwich";
}
static const char* dynamicsPrecisionName(const DynamicsPlan&){return "FP32";}
static BRUHT_DYN float dynFM(float a,float b,float c){return fmaf(a,b,c);}
static BRUHT_DYN bool dynFinite(float a){return a==a && fabsf(a)<=3.402823466e38f;}
static BRUHT_DYN float dynNorm2(const SeedPoint& q){
    float n=0.f;
    for(int i=0;i<16;++i)n=dynFM(q.v[i],q.v[i],n);
    return n;
}
static BRUHT_DYN SeedPoint dynSquare(const SeedPoint& q,const SeedPoint& c){
    SeedPoint r{};float real=q.v[0]*q.v[0];
    for(int i=1;i<16;++i)real=dynFM(-q.v[i],q.v[i],real);
    r.v[0]=real+c.v[0];const float twice=2.f*q.v[0];
    for(int i=1;i<16;++i)r.v[i]=dynFM(twice,q.v[i],c.v[i]);
    return r;
}
    // Exact identity: (q*u)*q = 2*Re(q*u)*q - |q|^2*conj(u) - [u,q,q].
    // The integer-generated associator correction vanishes on alternative subalgebras.
    static BRUHT_DYN SeedPoint dynCanonical2(const SeedPoint& q,const SeedPoint& c,const SeedPoint& u){
        float scalar=0.f,norm=0.f;
        scalar=dynFM(q.v[0],u.v[0],scalar);
        scalar=dynFM(q.v[1],-u.v[1],scalar);
        scalar+=scalar;
        norm=dynFM(q.v[0],q.v[0],norm);
        norm=dynFM(q.v[1],q.v[1],norm);
        SeedPoint s{},r{};r.v[0]=c.v[0];r.v[1]=c.v[1];
        s.v[0]=dynFM(scalar,q.v[0],-norm*u.v[0]);
        s.v[1]=dynFM(scalar,q.v[1],norm*u.v[1]);
        r.v[0]=dynFM(s.v[0],u.v[0],r.v[0]);
        r.v[0]=dynFM(s.v[1],u.v[1],r.v[0]);
        r.v[1]=dynFM(s.v[1],u.v[0],r.v[1]);
        r.v[1]=dynFM(-s.v[0],u.v[1],r.v[1]);
        return r;
    }

    // Exact identity: (q*u)*q = 2*Re(q*u)*q - |q|^2*conj(u) - [u,q,q].
    // The integer-generated associator correction vanishes on alternative subalgebras.
    static BRUHT_DYN SeedPoint dynCanonical4(const SeedPoint& q,const SeedPoint& c,const SeedPoint& u){
        float scalar=0.f,norm=0.f;
        scalar=dynFM(q.v[0],u.v[0],scalar);
        scalar=dynFM(q.v[1],-u.v[1],scalar);
        scalar+=scalar;
        norm=dynFM(q.v[0],q.v[0],norm);
        norm=dynFM(q.v[1],q.v[1],norm);
        norm=dynFM(q.v[2],q.v[2],norm);
        norm=dynFM(q.v[3],q.v[3],norm);
        SeedPoint s{},r{};r.v[0]=c.v[0];r.v[1]=c.v[1];r.v[2]=c.v[2];r.v[3]=c.v[3];
        s.v[0]=dynFM(scalar,q.v[0],-norm*u.v[0]);
        s.v[1]=dynFM(scalar,q.v[1],norm*u.v[1]);
        s.v[2]=scalar*q.v[2];
        s.v[3]=scalar*q.v[3];
        r.v[0]=dynFM(s.v[0],u.v[0],r.v[0]);
        r.v[0]=dynFM(s.v[1],u.v[1],r.v[0]);
        r.v[1]=dynFM(s.v[1],u.v[0],r.v[1]);
        r.v[1]=dynFM(-s.v[0],u.v[1],r.v[1]);
        r.v[2]=dynFM(s.v[2],u.v[0],r.v[2]);
        r.v[2]=dynFM(-s.v[3],u.v[1],r.v[2]);
        r.v[3]=dynFM(s.v[3],u.v[0],r.v[3]);
        r.v[3]=dynFM(s.v[2],u.v[1],r.v[3]);
        return r;
    }

    // Exact identity: (q*u)*q = 2*Re(q*u)*q - |q|^2*conj(u) - [u,q,q].
    // The integer-generated associator correction vanishes on alternative subalgebras.
    static BRUHT_DYN SeedPoint dynCanonical8(const SeedPoint& q,const SeedPoint& c,const SeedPoint& u){
        float scalar=0.f,norm=0.f;
        scalar=dynFM(q.v[0],u.v[0],scalar);
        scalar=dynFM(q.v[1],-u.v[1],scalar);
        scalar=dynFM(q.v[8],-u.v[8],scalar);
        scalar=dynFM(q.v[9],-u.v[9],scalar);
        scalar=dynFM(q.v[10],-u.v[10],scalar);
        scalar+=scalar;
        norm=dynFM(q.v[0],q.v[0],norm);
        norm=dynFM(q.v[1],q.v[1],norm);
        norm=dynFM(q.v[2],q.v[2],norm);
        norm=dynFM(q.v[3],q.v[3],norm);
        norm=dynFM(q.v[8],q.v[8],norm);
        norm=dynFM(q.v[9],q.v[9],norm);
        norm=dynFM(q.v[10],q.v[10],norm);
        norm=dynFM(q.v[11],q.v[11],norm);
        SeedPoint s{},r{};r.v[0]=c.v[0];r.v[1]=c.v[1];r.v[2]=c.v[2];r.v[3]=c.v[3];r.v[8]=c.v[8];r.v[9]=c.v[9];r.v[10]=c.v[10];r.v[11]=c.v[11];
        s.v[0]=dynFM(scalar,q.v[0],-norm*u.v[0]);
        s.v[1]=dynFM(scalar,q.v[1],norm*u.v[1]);
        s.v[2]=scalar*q.v[2];
        s.v[3]=scalar*q.v[3];
        s.v[8]=dynFM(scalar,q.v[8],norm*u.v[8]);
        s.v[9]=dynFM(scalar,q.v[9],norm*u.v[9]);
        s.v[10]=dynFM(scalar,q.v[10],norm*u.v[10]);
        s.v[11]=scalar*q.v[11];
        r.v[0]=dynFM(s.v[0],u.v[0],r.v[0]);
        r.v[0]=dynFM(s.v[1],u.v[1],r.v[0]);
        r.v[0]=dynFM(s.v[8],u.v[8],r.v[0]);
        r.v[0]=dynFM(s.v[9],u.v[9],r.v[0]);
        r.v[0]=dynFM(s.v[10],u.v[10],r.v[0]);
        r.v[1]=dynFM(s.v[1],u.v[0],r.v[1]);
        r.v[1]=dynFM(-s.v[0],u.v[1],r.v[1]);
        r.v[1]=dynFM(s.v[9],u.v[8],r.v[1]);
        r.v[1]=dynFM(-s.v[8],u.v[9],r.v[1]);
        r.v[1]=dynFM(-s.v[11],u.v[10],r.v[1]);
        r.v[2]=dynFM(s.v[2],u.v[0],r.v[2]);
        r.v[2]=dynFM(-s.v[3],u.v[1],r.v[2]);
        r.v[2]=dynFM(s.v[10],u.v[8],r.v[2]);
        r.v[2]=dynFM(s.v[11],u.v[9],r.v[2]);
        r.v[2]=dynFM(-s.v[8],u.v[10],r.v[2]);
        r.v[3]=dynFM(s.v[3],u.v[0],r.v[3]);
        r.v[3]=dynFM(s.v[2],u.v[1],r.v[3]);
        r.v[3]=dynFM(s.v[11],u.v[8],r.v[3]);
        r.v[3]=dynFM(-s.v[10],u.v[9],r.v[3]);
        r.v[3]=dynFM(s.v[9],u.v[10],r.v[3]);
        r.v[8]=dynFM(s.v[8],u.v[0],r.v[8]);
        r.v[8]=dynFM(-s.v[9],u.v[1],r.v[8]);
        r.v[8]=dynFM(-s.v[0],u.v[8],r.v[8]);
        r.v[8]=dynFM(s.v[1],u.v[9],r.v[8]);
        r.v[8]=dynFM(s.v[2],u.v[10],r.v[8]);
        r.v[9]=dynFM(s.v[9],u.v[0],r.v[9]);
        r.v[9]=dynFM(s.v[8],u.v[1],r.v[9]);
        r.v[9]=dynFM(-s.v[1],u.v[8],r.v[9]);
        r.v[9]=dynFM(-s.v[0],u.v[9],r.v[9]);
        r.v[9]=dynFM(-s.v[3],u.v[10],r.v[9]);
        r.v[10]=dynFM(s.v[10],u.v[0],r.v[10]);
        r.v[10]=dynFM(s.v[11],u.v[1],r.v[10]);
        r.v[10]=dynFM(-s.v[2],u.v[8],r.v[10]);
        r.v[10]=dynFM(s.v[3],u.v[9],r.v[10]);
        r.v[10]=dynFM(-s.v[0],u.v[10],r.v[10]);
        r.v[11]=dynFM(s.v[11],u.v[0],r.v[11]);
        r.v[11]=dynFM(-s.v[10],u.v[1],r.v[11]);
        r.v[11]=dynFM(-s.v[3],u.v[8],r.v[11]);
        r.v[11]=dynFM(-s.v[2],u.v[9],r.v[11]);
        r.v[11]=dynFM(s.v[1],u.v[10],r.v[11]);
        return r;
    }

    // Exact identity: (q*u)*q = 2*Re(q*u)*q - |q|^2*conj(u) - [u,q,q].
    // The integer-generated associator correction vanishes on alternative subalgebras.
    static BRUHT_DYN SeedPoint dynCanonical16(const SeedPoint& q,const SeedPoint& c,const SeedPoint& u){
        float scalar=0.f,norm=0.f;
        scalar=dynFM(q.v[0],u.v[0],scalar);
        scalar=dynFM(q.v[1],-u.v[1],scalar);
        scalar=dynFM(q.v[8],-u.v[8],scalar);
        scalar=dynFM(q.v[9],-u.v[9],scalar);
        scalar=dynFM(q.v[10],-u.v[10],scalar);
        scalar+=scalar;
        norm=dynFM(q.v[0],q.v[0],norm);
        norm=dynFM(q.v[1],q.v[1],norm);
        norm=dynFM(q.v[2],q.v[2],norm);
        norm=dynFM(q.v[3],q.v[3],norm);
        norm=dynFM(q.v[4],q.v[4],norm);
        norm=dynFM(q.v[5],q.v[5],norm);
        norm=dynFM(q.v[6],q.v[6],norm);
        norm=dynFM(q.v[7],q.v[7],norm);
        norm=dynFM(q.v[8],q.v[8],norm);
        norm=dynFM(q.v[9],q.v[9],norm);
        norm=dynFM(q.v[10],q.v[10],norm);
        norm=dynFM(q.v[11],q.v[11],norm);
        norm=dynFM(q.v[12],q.v[12],norm);
        norm=dynFM(q.v[13],q.v[13],norm);
        norm=dynFM(q.v[14],q.v[14],norm);
        norm=dynFM(q.v[15],q.v[15],norm);
        SeedPoint s{},r=c;
        s.v[0]=dynFM(scalar,q.v[0],-norm*u.v[0]);
        s.v[1]=dynFM(scalar,q.v[1],norm*u.v[1]);
        s.v[1]=dynFM(2.0f*u.v[10],q.v[4]*q.v[15],s.v[1]);
        s.v[1]=dynFM(-2.0f*u.v[10],q.v[5]*q.v[14],s.v[1]);
        s.v[1]=dynFM(2.0f*u.v[10],q.v[6]*q.v[13],s.v[1]);
        s.v[1]=dynFM(-2.0f*u.v[10],q.v[7]*q.v[12],s.v[1]);
        s.v[2]=scalar*q.v[2];
        s.v[2]=dynFM(-2.0f*u.v[9],q.v[4]*q.v[15],s.v[2]);
        s.v[2]=dynFM(2.0f*u.v[9],q.v[5]*q.v[14],s.v[2]);
        s.v[2]=dynFM(-2.0f*u.v[9],q.v[6]*q.v[13],s.v[2]);
        s.v[2]=dynFM(2.0f*u.v[9],q.v[7]*q.v[12],s.v[2]);
        s.v[3]=scalar*q.v[3];
        s.v[3]=dynFM(2.0f*u.v[9],q.v[4]*q.v[14],s.v[3]);
        s.v[3]=dynFM(2.0f*u.v[9],q.v[5]*q.v[15],s.v[3]);
        s.v[3]=dynFM(-2.0f*u.v[9],q.v[6]*q.v[12],s.v[3]);
        s.v[3]=dynFM(-2.0f*u.v[9],q.v[7]*q.v[13],s.v[3]);
        s.v[3]=dynFM(-2.0f*u.v[10],q.v[4]*q.v[13],s.v[3]);
        s.v[3]=dynFM(2.0f*u.v[10],q.v[5]*q.v[12],s.v[3]);
        s.v[3]=dynFM(2.0f*u.v[10],q.v[6]*q.v[15],s.v[3]);
        s.v[3]=dynFM(-2.0f*u.v[10],q.v[7]*q.v[14],s.v[3]);
        s.v[4]=scalar*q.v[4];
        s.v[4]=dynFM(2.0f*u.v[9],q.v[2]*q.v[15],s.v[4]);
        s.v[4]=dynFM(-2.0f*u.v[9],q.v[3]*q.v[14],s.v[4]);
        s.v[4]=dynFM(2.0f*u.v[9],q.v[6]*q.v[11],s.v[4]);
        s.v[4]=dynFM(-2.0f*u.v[9],q.v[7]*q.v[10],s.v[4]);
        s.v[4]=dynFM(-2.0f*u.v[10],q.v[1]*q.v[15],s.v[4]);
        s.v[4]=dynFM(2.0f*u.v[10],q.v[3]*q.v[13],s.v[4]);
        s.v[4]=dynFM(-2.0f*u.v[10],q.v[5]*q.v[11],s.v[4]);
        s.v[4]=dynFM(2.0f*u.v[10],q.v[7]*q.v[9],s.v[4]);
        s.v[5]=scalar*q.v[5];
        s.v[5]=dynFM(-2.0f*u.v[9],q.v[2]*q.v[14],s.v[5]);
        s.v[5]=dynFM(-2.0f*u.v[9],q.v[3]*q.v[15],s.v[5]);
        s.v[5]=dynFM(2.0f*u.v[9],q.v[6]*q.v[10],s.v[5]);
        s.v[5]=dynFM(2.0f*u.v[9],q.v[7]*q.v[11],s.v[5]);
        s.v[5]=dynFM(2.0f*u.v[10],q.v[1]*q.v[14],s.v[5]);
        s.v[5]=dynFM(-2.0f*u.v[10],q.v[3]*q.v[12],s.v[5]);
        s.v[5]=dynFM(2.0f*u.v[10],q.v[4]*q.v[11],s.v[5]);
        s.v[5]=dynFM(-2.0f*u.v[10],q.v[6]*q.v[9],s.v[5]);
        s.v[6]=scalar*q.v[6];
        s.v[6]=dynFM(2.0f*u.v[9],q.v[2]*q.v[13],s.v[6]);
        s.v[6]=dynFM(2.0f*u.v[9],q.v[3]*q.v[12],s.v[6]);
        s.v[6]=dynFM(-2.0f*u.v[9],q.v[4]*q.v[11],s.v[6]);
        s.v[6]=dynFM(-2.0f*u.v[9],q.v[5]*q.v[10],s.v[6]);
        s.v[6]=dynFM(-2.0f*u.v[10],q.v[1]*q.v[13],s.v[6]);
        s.v[6]=dynFM(-2.0f*u.v[10],q.v[3]*q.v[15],s.v[6]);
        s.v[6]=dynFM(2.0f*u.v[10],q.v[5]*q.v[9],s.v[6]);
        s.v[6]=dynFM(2.0f*u.v[10],q.v[7]*q.v[11],s.v[6]);
        s.v[7]=scalar*q.v[7];
        s.v[7]=dynFM(-2.0f*u.v[9],q.v[2]*q.v[12],s.v[7]);
        s.v[7]=dynFM(2.0f*u.v[9],q.v[3]*q.v[13],s.v[7]);
        s.v[7]=dynFM(2.0f*u.v[9],q.v[4]*q.v[10],s.v[7]);
        s.v[7]=dynFM(-2.0f*u.v[9],q.v[5]*q.v[11],s.v[7]);
        s.v[7]=dynFM(2.0f*u.v[10],q.v[1]*q.v[12],s.v[7]);
        s.v[7]=dynFM(2.0f*u.v[10],q.v[3]*q.v[14],s.v[7]);
        s.v[7]=dynFM(-2.0f*u.v[10],q.v[4]*q.v[9],s.v[7]);
        s.v[7]=dynFM(-2.0f*u.v[10],q.v[6]*q.v[11],s.v[7]);
        s.v[8]=dynFM(scalar,q.v[8],norm*u.v[8]);
        s.v[9]=dynFM(scalar,q.v[9],norm*u.v[9]);
        s.v[10]=dynFM(scalar,q.v[10],norm*u.v[10]);
        s.v[10]=dynFM(2.0f*u.v[1],q.v[4]*q.v[15],s.v[10]);
        s.v[10]=dynFM(-2.0f*u.v[1],q.v[5]*q.v[14],s.v[10]);
        s.v[10]=dynFM(2.0f*u.v[1],q.v[6]*q.v[13],s.v[10]);
        s.v[10]=dynFM(-2.0f*u.v[1],q.v[7]*q.v[12],s.v[10]);
        s.v[11]=scalar*q.v[11];
        s.v[11]=dynFM(-2.0f*u.v[1],q.v[4]*q.v[14],s.v[11]);
        s.v[11]=dynFM(-2.0f*u.v[1],q.v[5]*q.v[15],s.v[11]);
        s.v[11]=dynFM(2.0f*u.v[1],q.v[6]*q.v[12],s.v[11]);
        s.v[11]=dynFM(2.0f*u.v[1],q.v[7]*q.v[13],s.v[11]);
        s.v[12]=scalar*q.v[12];
        s.v[12]=dynFM(-2.0f*u.v[1],q.v[2]*q.v[15],s.v[12]);
        s.v[12]=dynFM(2.0f*u.v[1],q.v[3]*q.v[14],s.v[12]);
        s.v[12]=dynFM(-2.0f*u.v[1],q.v[6]*q.v[11],s.v[12]);
        s.v[12]=dynFM(2.0f*u.v[1],q.v[7]*q.v[10],s.v[12]);
        s.v[13]=scalar*q.v[13];
        s.v[13]=dynFM(2.0f*u.v[1],q.v[2]*q.v[14],s.v[13]);
        s.v[13]=dynFM(2.0f*u.v[1],q.v[3]*q.v[15],s.v[13]);
        s.v[13]=dynFM(-2.0f*u.v[1],q.v[6]*q.v[10],s.v[13]);
        s.v[13]=dynFM(-2.0f*u.v[1],q.v[7]*q.v[11],s.v[13]);
        s.v[14]=scalar*q.v[14];
        s.v[14]=dynFM(-2.0f*u.v[1],q.v[2]*q.v[13],s.v[14]);
        s.v[14]=dynFM(-2.0f*u.v[1],q.v[3]*q.v[12],s.v[14]);
        s.v[14]=dynFM(2.0f*u.v[1],q.v[4]*q.v[11],s.v[14]);
        s.v[14]=dynFM(2.0f*u.v[1],q.v[5]*q.v[10],s.v[14]);
        s.v[15]=scalar*q.v[15];
        s.v[15]=dynFM(2.0f*u.v[1],q.v[2]*q.v[12],s.v[15]);
        s.v[15]=dynFM(-2.0f*u.v[1],q.v[3]*q.v[13],s.v[15]);
        s.v[15]=dynFM(-2.0f*u.v[1],q.v[4]*q.v[10],s.v[15]);
        s.v[15]=dynFM(2.0f*u.v[1],q.v[5]*q.v[11],s.v[15]);
        r.v[0]=dynFM(s.v[0],u.v[0],r.v[0]);
        r.v[0]=dynFM(s.v[1],u.v[1],r.v[0]);
        r.v[0]=dynFM(s.v[8],u.v[8],r.v[0]);
        r.v[0]=dynFM(s.v[9],u.v[9],r.v[0]);
        r.v[0]=dynFM(s.v[10],u.v[10],r.v[0]);
        r.v[1]=dynFM(s.v[1],u.v[0],r.v[1]);
        r.v[1]=dynFM(-s.v[0],u.v[1],r.v[1]);
        r.v[1]=dynFM(s.v[9],u.v[8],r.v[1]);
        r.v[1]=dynFM(-s.v[8],u.v[9],r.v[1]);
        r.v[1]=dynFM(-s.v[11],u.v[10],r.v[1]);
        r.v[2]=dynFM(s.v[2],u.v[0],r.v[2]);
        r.v[2]=dynFM(-s.v[3],u.v[1],r.v[2]);
        r.v[2]=dynFM(s.v[10],u.v[8],r.v[2]);
        r.v[2]=dynFM(s.v[11],u.v[9],r.v[2]);
        r.v[2]=dynFM(-s.v[8],u.v[10],r.v[2]);
        r.v[3]=dynFM(s.v[3],u.v[0],r.v[3]);
        r.v[3]=dynFM(s.v[2],u.v[1],r.v[3]);
        r.v[3]=dynFM(s.v[11],u.v[8],r.v[3]);
        r.v[3]=dynFM(-s.v[10],u.v[9],r.v[3]);
        r.v[3]=dynFM(s.v[9],u.v[10],r.v[3]);
        r.v[4]=dynFM(s.v[4],u.v[0],r.v[4]);
        r.v[4]=dynFM(-s.v[5],u.v[1],r.v[4]);
        r.v[4]=dynFM(s.v[12],u.v[8],r.v[4]);
        r.v[4]=dynFM(s.v[13],u.v[9],r.v[4]);
        r.v[4]=dynFM(s.v[14],u.v[10],r.v[4]);
        r.v[5]=dynFM(s.v[5],u.v[0],r.v[5]);
        r.v[5]=dynFM(s.v[4],u.v[1],r.v[5]);
        r.v[5]=dynFM(s.v[13],u.v[8],r.v[5]);
        r.v[5]=dynFM(-s.v[12],u.v[9],r.v[5]);
        r.v[5]=dynFM(s.v[15],u.v[10],r.v[5]);
        r.v[6]=dynFM(s.v[6],u.v[0],r.v[6]);
        r.v[6]=dynFM(s.v[7],u.v[1],r.v[6]);
        r.v[6]=dynFM(s.v[14],u.v[8],r.v[6]);
        r.v[6]=dynFM(-s.v[15],u.v[9],r.v[6]);
        r.v[6]=dynFM(-s.v[12],u.v[10],r.v[6]);
        r.v[7]=dynFM(s.v[7],u.v[0],r.v[7]);
        r.v[7]=dynFM(-s.v[6],u.v[1],r.v[7]);
        r.v[7]=dynFM(s.v[15],u.v[8],r.v[7]);
        r.v[7]=dynFM(s.v[14],u.v[9],r.v[7]);
        r.v[7]=dynFM(-s.v[13],u.v[10],r.v[7]);
        r.v[8]=dynFM(s.v[8],u.v[0],r.v[8]);
        r.v[8]=dynFM(-s.v[9],u.v[1],r.v[8]);
        r.v[8]=dynFM(-s.v[0],u.v[8],r.v[8]);
        r.v[8]=dynFM(s.v[1],u.v[9],r.v[8]);
        r.v[8]=dynFM(s.v[2],u.v[10],r.v[8]);
        r.v[9]=dynFM(s.v[9],u.v[0],r.v[9]);
        r.v[9]=dynFM(s.v[8],u.v[1],r.v[9]);
        r.v[9]=dynFM(-s.v[1],u.v[8],r.v[9]);
        r.v[9]=dynFM(-s.v[0],u.v[9],r.v[9]);
        r.v[9]=dynFM(-s.v[3],u.v[10],r.v[9]);
        r.v[10]=dynFM(s.v[10],u.v[0],r.v[10]);
        r.v[10]=dynFM(s.v[11],u.v[1],r.v[10]);
        r.v[10]=dynFM(-s.v[2],u.v[8],r.v[10]);
        r.v[10]=dynFM(s.v[3],u.v[9],r.v[10]);
        r.v[10]=dynFM(-s.v[0],u.v[10],r.v[10]);
        r.v[11]=dynFM(s.v[11],u.v[0],r.v[11]);
        r.v[11]=dynFM(-s.v[10],u.v[1],r.v[11]);
        r.v[11]=dynFM(-s.v[3],u.v[8],r.v[11]);
        r.v[11]=dynFM(-s.v[2],u.v[9],r.v[11]);
        r.v[11]=dynFM(s.v[1],u.v[10],r.v[11]);
        r.v[12]=dynFM(s.v[12],u.v[0],r.v[12]);
        r.v[12]=dynFM(s.v[13],u.v[1],r.v[12]);
        r.v[12]=dynFM(-s.v[4],u.v[8],r.v[12]);
        r.v[12]=dynFM(s.v[5],u.v[9],r.v[12]);
        r.v[12]=dynFM(s.v[6],u.v[10],r.v[12]);
        r.v[13]=dynFM(s.v[13],u.v[0],r.v[13]);
        r.v[13]=dynFM(-s.v[12],u.v[1],r.v[13]);
        r.v[13]=dynFM(-s.v[5],u.v[8],r.v[13]);
        r.v[13]=dynFM(-s.v[4],u.v[9],r.v[13]);
        r.v[13]=dynFM(s.v[7],u.v[10],r.v[13]);
        r.v[14]=dynFM(s.v[14],u.v[0],r.v[14]);
        r.v[14]=dynFM(-s.v[15],u.v[1],r.v[14]);
        r.v[14]=dynFM(-s.v[6],u.v[8],r.v[14]);
        r.v[14]=dynFM(-s.v[7],u.v[9],r.v[14]);
        r.v[14]=dynFM(-s.v[4],u.v[10],r.v[14]);
        r.v[15]=dynFM(s.v[15],u.v[0],r.v[15]);
        r.v[15]=dynFM(s.v[14],u.v[1],r.v[15]);
        r.v[15]=dynFM(-s.v[7],u.v[8],r.v[15]);
        r.v[15]=dynFM(s.v[6],u.v[9],r.v[15]);
        r.v[15]=dynFM(-s.v[5],u.v[10],r.v[15]);
        return r;
    }

    // Exact identity: (q*u)*q = 2*Re(q*u)*q - |q|^2*conj(u) - [u,q,q].
    // The integer-generated associator correction vanishes on alternative subalgebras.
    static BRUHT_DYN SeedPoint dynBasis16(const SeedPoint& q,const SeedPoint& c,const SeedPoint& u){
        float scalar=0.f,norm=0.f;
        scalar=dynFM(q.v[8],-u.v[8],scalar);
        scalar+=scalar;
        norm=dynFM(q.v[0],q.v[0],norm);
        norm=dynFM(q.v[1],q.v[1],norm);
        norm=dynFM(q.v[2],q.v[2],norm);
        norm=dynFM(q.v[3],q.v[3],norm);
        norm=dynFM(q.v[4],q.v[4],norm);
        norm=dynFM(q.v[5],q.v[5],norm);
        norm=dynFM(q.v[6],q.v[6],norm);
        norm=dynFM(q.v[7],q.v[7],norm);
        norm=dynFM(q.v[8],q.v[8],norm);
        norm=dynFM(q.v[9],q.v[9],norm);
        norm=dynFM(q.v[10],q.v[10],norm);
        norm=dynFM(q.v[11],q.v[11],norm);
        norm=dynFM(q.v[12],q.v[12],norm);
        norm=dynFM(q.v[13],q.v[13],norm);
        norm=dynFM(q.v[14],q.v[14],norm);
        norm=dynFM(q.v[15],q.v[15],norm);
        SeedPoint s{},r=c;
        s.v[0]=scalar*q.v[0];
        s.v[1]=scalar*q.v[1];
        s.v[2]=scalar*q.v[2];
        s.v[3]=scalar*q.v[3];
        s.v[4]=scalar*q.v[4];
        s.v[5]=scalar*q.v[5];
        s.v[6]=scalar*q.v[6];
        s.v[7]=scalar*q.v[7];
        s.v[8]=dynFM(scalar,q.v[8],norm*u.v[8]);
        s.v[9]=scalar*q.v[9];
        s.v[10]=scalar*q.v[10];
        s.v[11]=scalar*q.v[11];
        s.v[12]=scalar*q.v[12];
        s.v[13]=scalar*q.v[13];
        s.v[14]=scalar*q.v[14];
        s.v[15]=scalar*q.v[15];
        r.v[0]=dynFM(s.v[8],u.v[8],r.v[0]);
        r.v[1]=dynFM(s.v[9],u.v[8],r.v[1]);
        r.v[2]=dynFM(s.v[10],u.v[8],r.v[2]);
        r.v[3]=dynFM(s.v[11],u.v[8],r.v[3]);
        r.v[4]=dynFM(s.v[12],u.v[8],r.v[4]);
        r.v[5]=dynFM(s.v[13],u.v[8],r.v[5]);
        r.v[6]=dynFM(s.v[14],u.v[8],r.v[6]);
        r.v[7]=dynFM(s.v[15],u.v[8],r.v[7]);
        r.v[8]=dynFM(-s.v[0],u.v[8],r.v[8]);
        r.v[9]=dynFM(-s.v[1],u.v[8],r.v[9]);
        r.v[10]=dynFM(-s.v[2],u.v[8],r.v[10]);
        r.v[11]=dynFM(-s.v[3],u.v[8],r.v[11]);
        r.v[12]=dynFM(-s.v[4],u.v[8],r.v[12]);
        r.v[13]=dynFM(-s.v[5],u.v[8],r.v[13]);
        r.v[14]=dynFM(-s.v[6],u.v[8],r.v[14]);
        r.v[15]=dynFM(-s.v[7],u.v[8],r.v[15]);
        return r;
    }

    // Exact identity: (q*u)*q = 2*Re(q*u)*q - |q|^2*conj(u) - [u,q,q].
    // The integer-generated associator correction vanishes on alternative subalgebras.
    static BRUHT_DYN SeedPoint dynZero16(const SeedPoint& q,const SeedPoint& c,const SeedPoint& u){
        float scalar=0.f,norm=0.f;
        scalar=dynFM(q.v[1],-u.v[1],scalar);
        scalar=dynFM(q.v[10],-u.v[10],scalar);
        scalar+=scalar;
        norm=dynFM(q.v[0],q.v[0],norm);
        norm=dynFM(q.v[1],q.v[1],norm);
        norm=dynFM(q.v[2],q.v[2],norm);
        norm=dynFM(q.v[3],q.v[3],norm);
        norm=dynFM(q.v[4],q.v[4],norm);
        norm=dynFM(q.v[5],q.v[5],norm);
        norm=dynFM(q.v[6],q.v[6],norm);
        norm=dynFM(q.v[7],q.v[7],norm);
        norm=dynFM(q.v[8],q.v[8],norm);
        norm=dynFM(q.v[9],q.v[9],norm);
        norm=dynFM(q.v[10],q.v[10],norm);
        norm=dynFM(q.v[11],q.v[11],norm);
        norm=dynFM(q.v[12],q.v[12],norm);
        norm=dynFM(q.v[13],q.v[13],norm);
        norm=dynFM(q.v[14],q.v[14],norm);
        norm=dynFM(q.v[15],q.v[15],norm);
        SeedPoint s{},r=c;
        s.v[0]=scalar*q.v[0];
        s.v[1]=dynFM(scalar,q.v[1],norm*u.v[1]);
        s.v[1]=dynFM(2.0f*u.v[10],q.v[4]*q.v[15],s.v[1]);
        s.v[1]=dynFM(-2.0f*u.v[10],q.v[5]*q.v[14],s.v[1]);
        s.v[1]=dynFM(2.0f*u.v[10],q.v[6]*q.v[13],s.v[1]);
        s.v[1]=dynFM(-2.0f*u.v[10],q.v[7]*q.v[12],s.v[1]);
        s.v[2]=scalar*q.v[2];
        s.v[3]=scalar*q.v[3];
        s.v[3]=dynFM(-2.0f*u.v[10],q.v[4]*q.v[13],s.v[3]);
        s.v[3]=dynFM(2.0f*u.v[10],q.v[5]*q.v[12],s.v[3]);
        s.v[3]=dynFM(2.0f*u.v[10],q.v[6]*q.v[15],s.v[3]);
        s.v[3]=dynFM(-2.0f*u.v[10],q.v[7]*q.v[14],s.v[3]);
        s.v[4]=scalar*q.v[4];
        s.v[4]=dynFM(-2.0f*u.v[10],q.v[1]*q.v[15],s.v[4]);
        s.v[4]=dynFM(2.0f*u.v[10],q.v[3]*q.v[13],s.v[4]);
        s.v[4]=dynFM(-2.0f*u.v[10],q.v[5]*q.v[11],s.v[4]);
        s.v[4]=dynFM(2.0f*u.v[10],q.v[7]*q.v[9],s.v[4]);
        s.v[5]=scalar*q.v[5];
        s.v[5]=dynFM(2.0f*u.v[10],q.v[1]*q.v[14],s.v[5]);
        s.v[5]=dynFM(-2.0f*u.v[10],q.v[3]*q.v[12],s.v[5]);
        s.v[5]=dynFM(2.0f*u.v[10],q.v[4]*q.v[11],s.v[5]);
        s.v[5]=dynFM(-2.0f*u.v[10],q.v[6]*q.v[9],s.v[5]);
        s.v[6]=scalar*q.v[6];
        s.v[6]=dynFM(-2.0f*u.v[10],q.v[1]*q.v[13],s.v[6]);
        s.v[6]=dynFM(-2.0f*u.v[10],q.v[3]*q.v[15],s.v[6]);
        s.v[6]=dynFM(2.0f*u.v[10],q.v[5]*q.v[9],s.v[6]);
        s.v[6]=dynFM(2.0f*u.v[10],q.v[7]*q.v[11],s.v[6]);
        s.v[7]=scalar*q.v[7];
        s.v[7]=dynFM(2.0f*u.v[10],q.v[1]*q.v[12],s.v[7]);
        s.v[7]=dynFM(2.0f*u.v[10],q.v[3]*q.v[14],s.v[7]);
        s.v[7]=dynFM(-2.0f*u.v[10],q.v[4]*q.v[9],s.v[7]);
        s.v[7]=dynFM(-2.0f*u.v[10],q.v[6]*q.v[11],s.v[7]);
        s.v[8]=scalar*q.v[8];
        s.v[9]=scalar*q.v[9];
        s.v[10]=dynFM(scalar,q.v[10],norm*u.v[10]);
        s.v[10]=dynFM(2.0f*u.v[1],q.v[4]*q.v[15],s.v[10]);
        s.v[10]=dynFM(-2.0f*u.v[1],q.v[5]*q.v[14],s.v[10]);
        s.v[10]=dynFM(2.0f*u.v[1],q.v[6]*q.v[13],s.v[10]);
        s.v[10]=dynFM(-2.0f*u.v[1],q.v[7]*q.v[12],s.v[10]);
        s.v[11]=scalar*q.v[11];
        s.v[11]=dynFM(-2.0f*u.v[1],q.v[4]*q.v[14],s.v[11]);
        s.v[11]=dynFM(-2.0f*u.v[1],q.v[5]*q.v[15],s.v[11]);
        s.v[11]=dynFM(2.0f*u.v[1],q.v[6]*q.v[12],s.v[11]);
        s.v[11]=dynFM(2.0f*u.v[1],q.v[7]*q.v[13],s.v[11]);
        s.v[12]=scalar*q.v[12];
        s.v[12]=dynFM(-2.0f*u.v[1],q.v[2]*q.v[15],s.v[12]);
        s.v[12]=dynFM(2.0f*u.v[1],q.v[3]*q.v[14],s.v[12]);
        s.v[12]=dynFM(-2.0f*u.v[1],q.v[6]*q.v[11],s.v[12]);
        s.v[12]=dynFM(2.0f*u.v[1],q.v[7]*q.v[10],s.v[12]);
        s.v[13]=scalar*q.v[13];
        s.v[13]=dynFM(2.0f*u.v[1],q.v[2]*q.v[14],s.v[13]);
        s.v[13]=dynFM(2.0f*u.v[1],q.v[3]*q.v[15],s.v[13]);
        s.v[13]=dynFM(-2.0f*u.v[1],q.v[6]*q.v[10],s.v[13]);
        s.v[13]=dynFM(-2.0f*u.v[1],q.v[7]*q.v[11],s.v[13]);
        s.v[14]=scalar*q.v[14];
        s.v[14]=dynFM(-2.0f*u.v[1],q.v[2]*q.v[13],s.v[14]);
        s.v[14]=dynFM(-2.0f*u.v[1],q.v[3]*q.v[12],s.v[14]);
        s.v[14]=dynFM(2.0f*u.v[1],q.v[4]*q.v[11],s.v[14]);
        s.v[14]=dynFM(2.0f*u.v[1],q.v[5]*q.v[10],s.v[14]);
        s.v[15]=scalar*q.v[15];
        s.v[15]=dynFM(2.0f*u.v[1],q.v[2]*q.v[12],s.v[15]);
        s.v[15]=dynFM(-2.0f*u.v[1],q.v[3]*q.v[13],s.v[15]);
        s.v[15]=dynFM(-2.0f*u.v[1],q.v[4]*q.v[10],s.v[15]);
        s.v[15]=dynFM(2.0f*u.v[1],q.v[5]*q.v[11],s.v[15]);
        r.v[0]=dynFM(s.v[1],u.v[1],r.v[0]);
        r.v[0]=dynFM(s.v[10],u.v[10],r.v[0]);
        r.v[1]=dynFM(-s.v[0],u.v[1],r.v[1]);
        r.v[1]=dynFM(-s.v[11],u.v[10],r.v[1]);
        r.v[2]=dynFM(-s.v[3],u.v[1],r.v[2]);
        r.v[2]=dynFM(-s.v[8],u.v[10],r.v[2]);
        r.v[3]=dynFM(s.v[2],u.v[1],r.v[3]);
        r.v[3]=dynFM(s.v[9],u.v[10],r.v[3]);
        r.v[4]=dynFM(-s.v[5],u.v[1],r.v[4]);
        r.v[4]=dynFM(s.v[14],u.v[10],r.v[4]);
        r.v[5]=dynFM(s.v[4],u.v[1],r.v[5]);
        r.v[5]=dynFM(s.v[15],u.v[10],r.v[5]);
        r.v[6]=dynFM(s.v[7],u.v[1],r.v[6]);
        r.v[6]=dynFM(-s.v[12],u.v[10],r.v[6]);
        r.v[7]=dynFM(-s.v[6],u.v[1],r.v[7]);
        r.v[7]=dynFM(-s.v[13],u.v[10],r.v[7]);
        r.v[8]=dynFM(-s.v[9],u.v[1],r.v[8]);
        r.v[8]=dynFM(s.v[2],u.v[10],r.v[8]);
        r.v[9]=dynFM(s.v[8],u.v[1],r.v[9]);
        r.v[9]=dynFM(-s.v[3],u.v[10],r.v[9]);
        r.v[10]=dynFM(s.v[11],u.v[1],r.v[10]);
        r.v[10]=dynFM(-s.v[0],u.v[10],r.v[10]);
        r.v[11]=dynFM(-s.v[10],u.v[1],r.v[11]);
        r.v[11]=dynFM(s.v[1],u.v[10],r.v[11]);
        r.v[12]=dynFM(s.v[13],u.v[1],r.v[12]);
        r.v[12]=dynFM(s.v[6],u.v[10],r.v[12]);
        r.v[13]=dynFM(-s.v[12],u.v[1],r.v[13]);
        r.v[13]=dynFM(s.v[7],u.v[10],r.v[13]);
        r.v[14]=dynFM(-s.v[15],u.v[1],r.v[14]);
        r.v[14]=dynFM(-s.v[4],u.v[10],r.v[14]);
        r.v[15]=dynFM(s.v[14],u.v[1],r.v[15]);
        r.v[15]=dynFM(-s.v[5],u.v[10],r.v[15]);
        return r;
    }

    // Exact identity: (q*u)*q = 2*Re(q*u)*q - |q|^2*conj(u) - [u,q,q].
    // The integer-generated associator correction vanishes on alternative subalgebras.
    static BRUHT_DYN SeedPoint dynNearZero16(const SeedPoint& q,const SeedPoint& c,const SeedPoint& u){
        float scalar=0.f,norm=0.f;
        scalar=dynFM(q.v[0],u.v[0],scalar);
        scalar=dynFM(q.v[1],-u.v[1],scalar);
        scalar=dynFM(q.v[10],-u.v[10],scalar);
        scalar+=scalar;
        norm=dynFM(q.v[0],q.v[0],norm);
        norm=dynFM(q.v[1],q.v[1],norm);
        norm=dynFM(q.v[2],q.v[2],norm);
        norm=dynFM(q.v[3],q.v[3],norm);
        norm=dynFM(q.v[4],q.v[4],norm);
        norm=dynFM(q.v[5],q.v[5],norm);
        norm=dynFM(q.v[6],q.v[6],norm);
        norm=dynFM(q.v[7],q.v[7],norm);
        norm=dynFM(q.v[8],q.v[8],norm);
        norm=dynFM(q.v[9],q.v[9],norm);
        norm=dynFM(q.v[10],q.v[10],norm);
        norm=dynFM(q.v[11],q.v[11],norm);
        norm=dynFM(q.v[12],q.v[12],norm);
        norm=dynFM(q.v[13],q.v[13],norm);
        norm=dynFM(q.v[14],q.v[14],norm);
        norm=dynFM(q.v[15],q.v[15],norm);
        SeedPoint s{},r=c;
        s.v[0]=dynFM(scalar,q.v[0],-norm*u.v[0]);
        s.v[1]=dynFM(scalar,q.v[1],norm*u.v[1]);
        s.v[1]=dynFM(2.0f*u.v[10],q.v[4]*q.v[15],s.v[1]);
        s.v[1]=dynFM(-2.0f*u.v[10],q.v[5]*q.v[14],s.v[1]);
        s.v[1]=dynFM(2.0f*u.v[10],q.v[6]*q.v[13],s.v[1]);
        s.v[1]=dynFM(-2.0f*u.v[10],q.v[7]*q.v[12],s.v[1]);
        s.v[2]=scalar*q.v[2];
        s.v[3]=scalar*q.v[3];
        s.v[3]=dynFM(-2.0f*u.v[10],q.v[4]*q.v[13],s.v[3]);
        s.v[3]=dynFM(2.0f*u.v[10],q.v[5]*q.v[12],s.v[3]);
        s.v[3]=dynFM(2.0f*u.v[10],q.v[6]*q.v[15],s.v[3]);
        s.v[3]=dynFM(-2.0f*u.v[10],q.v[7]*q.v[14],s.v[3]);
        s.v[4]=scalar*q.v[4];
        s.v[4]=dynFM(-2.0f*u.v[10],q.v[1]*q.v[15],s.v[4]);
        s.v[4]=dynFM(2.0f*u.v[10],q.v[3]*q.v[13],s.v[4]);
        s.v[4]=dynFM(-2.0f*u.v[10],q.v[5]*q.v[11],s.v[4]);
        s.v[4]=dynFM(2.0f*u.v[10],q.v[7]*q.v[9],s.v[4]);
        s.v[5]=scalar*q.v[5];
        s.v[5]=dynFM(2.0f*u.v[10],q.v[1]*q.v[14],s.v[5]);
        s.v[5]=dynFM(-2.0f*u.v[10],q.v[3]*q.v[12],s.v[5]);
        s.v[5]=dynFM(2.0f*u.v[10],q.v[4]*q.v[11],s.v[5]);
        s.v[5]=dynFM(-2.0f*u.v[10],q.v[6]*q.v[9],s.v[5]);
        s.v[6]=scalar*q.v[6];
        s.v[6]=dynFM(-2.0f*u.v[10],q.v[1]*q.v[13],s.v[6]);
        s.v[6]=dynFM(-2.0f*u.v[10],q.v[3]*q.v[15],s.v[6]);
        s.v[6]=dynFM(2.0f*u.v[10],q.v[5]*q.v[9],s.v[6]);
        s.v[6]=dynFM(2.0f*u.v[10],q.v[7]*q.v[11],s.v[6]);
        s.v[7]=scalar*q.v[7];
        s.v[7]=dynFM(2.0f*u.v[10],q.v[1]*q.v[12],s.v[7]);
        s.v[7]=dynFM(2.0f*u.v[10],q.v[3]*q.v[14],s.v[7]);
        s.v[7]=dynFM(-2.0f*u.v[10],q.v[4]*q.v[9],s.v[7]);
        s.v[7]=dynFM(-2.0f*u.v[10],q.v[6]*q.v[11],s.v[7]);
        s.v[8]=scalar*q.v[8];
        s.v[9]=scalar*q.v[9];
        s.v[10]=dynFM(scalar,q.v[10],norm*u.v[10]);
        s.v[10]=dynFM(2.0f*u.v[1],q.v[4]*q.v[15],s.v[10]);
        s.v[10]=dynFM(-2.0f*u.v[1],q.v[5]*q.v[14],s.v[10]);
        s.v[10]=dynFM(2.0f*u.v[1],q.v[6]*q.v[13],s.v[10]);
        s.v[10]=dynFM(-2.0f*u.v[1],q.v[7]*q.v[12],s.v[10]);
        s.v[11]=scalar*q.v[11];
        s.v[11]=dynFM(-2.0f*u.v[1],q.v[4]*q.v[14],s.v[11]);
        s.v[11]=dynFM(-2.0f*u.v[1],q.v[5]*q.v[15],s.v[11]);
        s.v[11]=dynFM(2.0f*u.v[1],q.v[6]*q.v[12],s.v[11]);
        s.v[11]=dynFM(2.0f*u.v[1],q.v[7]*q.v[13],s.v[11]);
        s.v[12]=scalar*q.v[12];
        s.v[12]=dynFM(-2.0f*u.v[1],q.v[2]*q.v[15],s.v[12]);
        s.v[12]=dynFM(2.0f*u.v[1],q.v[3]*q.v[14],s.v[12]);
        s.v[12]=dynFM(-2.0f*u.v[1],q.v[6]*q.v[11],s.v[12]);
        s.v[12]=dynFM(2.0f*u.v[1],q.v[7]*q.v[10],s.v[12]);
        s.v[13]=scalar*q.v[13];
        s.v[13]=dynFM(2.0f*u.v[1],q.v[2]*q.v[14],s.v[13]);
        s.v[13]=dynFM(2.0f*u.v[1],q.v[3]*q.v[15],s.v[13]);
        s.v[13]=dynFM(-2.0f*u.v[1],q.v[6]*q.v[10],s.v[13]);
        s.v[13]=dynFM(-2.0f*u.v[1],q.v[7]*q.v[11],s.v[13]);
        s.v[14]=scalar*q.v[14];
        s.v[14]=dynFM(-2.0f*u.v[1],q.v[2]*q.v[13],s.v[14]);
        s.v[14]=dynFM(-2.0f*u.v[1],q.v[3]*q.v[12],s.v[14]);
        s.v[14]=dynFM(2.0f*u.v[1],q.v[4]*q.v[11],s.v[14]);
        s.v[14]=dynFM(2.0f*u.v[1],q.v[5]*q.v[10],s.v[14]);
        s.v[15]=scalar*q.v[15];
        s.v[15]=dynFM(2.0f*u.v[1],q.v[2]*q.v[12],s.v[15]);
        s.v[15]=dynFM(-2.0f*u.v[1],q.v[3]*q.v[13],s.v[15]);
        s.v[15]=dynFM(-2.0f*u.v[1],q.v[4]*q.v[10],s.v[15]);
        s.v[15]=dynFM(2.0f*u.v[1],q.v[5]*q.v[11],s.v[15]);
        r.v[0]=dynFM(s.v[0],u.v[0],r.v[0]);
        r.v[0]=dynFM(s.v[1],u.v[1],r.v[0]);
        r.v[0]=dynFM(s.v[10],u.v[10],r.v[0]);
        r.v[1]=dynFM(s.v[1],u.v[0],r.v[1]);
        r.v[1]=dynFM(-s.v[0],u.v[1],r.v[1]);
        r.v[1]=dynFM(-s.v[11],u.v[10],r.v[1]);
        r.v[2]=dynFM(s.v[2],u.v[0],r.v[2]);
        r.v[2]=dynFM(-s.v[3],u.v[1],r.v[2]);
        r.v[2]=dynFM(-s.v[8],u.v[10],r.v[2]);
        r.v[3]=dynFM(s.v[3],u.v[0],r.v[3]);
        r.v[3]=dynFM(s.v[2],u.v[1],r.v[3]);
        r.v[3]=dynFM(s.v[9],u.v[10],r.v[3]);
        r.v[4]=dynFM(s.v[4],u.v[0],r.v[4]);
        r.v[4]=dynFM(-s.v[5],u.v[1],r.v[4]);
        r.v[4]=dynFM(s.v[14],u.v[10],r.v[4]);
        r.v[5]=dynFM(s.v[5],u.v[0],r.v[5]);
        r.v[5]=dynFM(s.v[4],u.v[1],r.v[5]);
        r.v[5]=dynFM(s.v[15],u.v[10],r.v[5]);
        r.v[6]=dynFM(s.v[6],u.v[0],r.v[6]);
        r.v[6]=dynFM(s.v[7],u.v[1],r.v[6]);
        r.v[6]=dynFM(-s.v[12],u.v[10],r.v[6]);
        r.v[7]=dynFM(s.v[7],u.v[0],r.v[7]);
        r.v[7]=dynFM(-s.v[6],u.v[1],r.v[7]);
        r.v[7]=dynFM(-s.v[13],u.v[10],r.v[7]);
        r.v[8]=dynFM(s.v[8],u.v[0],r.v[8]);
        r.v[8]=dynFM(-s.v[9],u.v[1],r.v[8]);
        r.v[8]=dynFM(s.v[2],u.v[10],r.v[8]);
        r.v[9]=dynFM(s.v[9],u.v[0],r.v[9]);
        r.v[9]=dynFM(s.v[8],u.v[1],r.v[9]);
        r.v[9]=dynFM(-s.v[3],u.v[10],r.v[9]);
        r.v[10]=dynFM(s.v[10],u.v[0],r.v[10]);
        r.v[10]=dynFM(s.v[11],u.v[1],r.v[10]);
        r.v[10]=dynFM(-s.v[0],u.v[10],r.v[10]);
        r.v[11]=dynFM(s.v[11],u.v[0],r.v[11]);
        r.v[11]=dynFM(-s.v[10],u.v[1],r.v[11]);
        r.v[11]=dynFM(s.v[1],u.v[10],r.v[11]);
        r.v[12]=dynFM(s.v[12],u.v[0],r.v[12]);
        r.v[12]=dynFM(s.v[13],u.v[1],r.v[12]);
        r.v[12]=dynFM(s.v[6],u.v[10],r.v[12]);
        r.v[13]=dynFM(s.v[13],u.v[0],r.v[13]);
        r.v[13]=dynFM(-s.v[12],u.v[1],r.v[13]);
        r.v[13]=dynFM(s.v[7],u.v[10],r.v[13]);
        r.v[14]=dynFM(s.v[14],u.v[0],r.v[14]);
        r.v[14]=dynFM(-s.v[15],u.v[1],r.v[14]);
        r.v[14]=dynFM(-s.v[4],u.v[10],r.v[14]);
        r.v[15]=dynFM(s.v[15],u.v[0],r.v[15]);
        r.v[15]=dynFM(s.v[14],u.v[1],r.v[15]);
        r.v[15]=dynFM(-s.v[5],u.v[10],r.v[15]);
        return r;
    }


static BRUHT_DYN DynamicsPlan pointDynamics(DynamicsPlan plan,const SeedPoint& c,const SeedPoint& q0){
    // A conservative safeguard for restored/frozen points: never truncate a
    // component because an old pool extends outside the new sampling plane.
    for(int i=0;i<16;++i)if(!(plan.supportMask&(1u<<i)) && (c.v[i]!=0.f || q0.v[i]!=0.f)){
        plan.dimension=16;plan.supportMask=0xffffu;plan.lowerGrowth=plan.fullLowerGrowth;plan.family=0;
        if(plan.kernel!=DynamicsKernel::Square)plan.kernel=DynamicsKernel::Sandwich;
        break;
    }
    return plan;
}
static BRUHT_DYN SeedPoint orbitStepPacked(const SeedPoint& q,const SeedPoint& c,const DynamicsPlan& p){
    if(p.kernel==DynamicsKernel::Square)return dynSquare(q,c);
    if(p.kernel==DynamicsKernel::ComplexTensor){
        SeedPoint r{};r.v[0]=c.v[0];r.v[1]=c.v[1];
        r.v[0]=dynFM(p.tensorScale,q.v[0]*q.v[0],r.v[0]);
        r.v[0]=dynFM(-p.tensorScale,q.v[1]*q.v[1],r.v[0]);
        r.v[1]=dynFM(2.f*p.tensorScale,q.v[0]*q.v[1],r.v[1]);
        return r;
    }
    if(p.dimension==2)return dynCanonical2(q,c,p.u);
    if(p.dimension==4)return dynCanonical4(q,c,p.u);
    if(p.dimension==8)return dynCanonical8(q,c,p.u);
    if(p.family==1)return dynBasis16(q,c,p.u);
    if(p.family==2)return dynZero16(q,c,p.u);
    if(p.family==3)return dynNearZero16(q,c,p.u);
    return dynCanonical16(q,c,p.u);
}
static SeedPoint packPoint(const Sedenion& q){SeedPoint p{};for(int i=0;i<16;++i)p.v[i]=float(q.v[i]);return p;}
static Sedenion unpackPoint(const SeedPoint& p){Sedenion q{};for(int i=0;i<16;++i)q.v[i]=p.v[i];return q;}
// DYNAMICS-MATH-END

struct SedenionParams {
    int parameterPlane=0, offsetDirection=2, viewPlane=0, slabMode=0, radiusIndex=0;
    double offsetMagnitude=0.35,offsetReal=0.22,thickness=0.3,centerU=0,centerV=0;
};
struct Frame {
    Sedenion c0,e1,e2,q0;
    Sedenion u=basisUnit(0);
    DynamicsPlan dynamics;
    std::array<Sedenion,dimension> axes;
    double bailout2=4.0;
};
// DYNAMICS-PREPARE-BEGIN
static uint32_t dynamicsMask(int dim){return dim==2?0x0003u:dim==4?0x000fu:dim==8?0x0f0fu:0xffffu;}
static float conservativeGrowth(const SeedPoint& u,bool core){
    // R_u^T R_u has diagonal |u|^2 and four off-diagonal pairs
    // +/-2*u1*u10. Its minimum eigenvalue is the stable sum below.
    long double n=0;for(int i=0;i<16;++i)n+=(long double)u.v[i]*u.v[i];
    if(!(n>0))return 0.f;
    const long double a=fabsl((long double)u.v[1])-fabsl((long double)u.v[10]);
    long double sigma2=(long double)u.v[0]*u.v[0]+(long double)u.v[8]*u.v[8]+
        (long double)u.v[9]*u.v[9]+a*a;
    sigma2=std::max(0.L,sigma2-64*std::numeric_limits<long double>::epsilon()*n);
    // For s=(qu)q and t=(bar(u)bar(q))q=2Re(qu)q-s, |s|=|t|;
    // <t,bar(u)>=|qu|^2. Hence |s|>=sigma^2|q|^2/|u| and
    // |s*bar(u)|>=sigma^3|q|^2/|u|. In the core, norms multiply.
    long double bound=core?n:sqrtl(sigma2)*sigma2/sqrtl(n);
    bound*=1.L-32.L*std::numeric_limits<float>::epsilon();
    return bound>0?std::nextafter(float(bound),0.f):0.f;
}
// Include every computational sampling direction, never just the view axes.
// Extra vectors may describe a wider retained pool. preserveCompatible pins a
// restored kernel/dimension only when it contains the entire required subspace.
static void prepareDynamics(Frame& f,const Sedenion* extraSamplingVectors=nullptr,size_t count=0,bool preserveCompatible=false){
    constexpr uint32_t canonical=(1u<<0)|(1u<<1)|(1u<<8)|(1u<<9)|(1u<<10);
    double norm=0;
    for(int i=0;i<16;++i){
        if(!std::isfinite(f.u.v[i]))throw std::runtime_error("Multiplier u must be finite");
        if(!(canonical&(1u<<i)) && f.u.v[i]!=0.)throw std::runtime_error("Multiplier u is outside the canonical support {0,1,8,9,10}");
        norm=std::hypot(norm,f.u.v[i]);
    }
    if(!(norm>0.))throw std::runtime_error("Multiplier u must be nonzero");
    const SeedPoint before=packPoint(f.u);
    const bool samePacked=std::memcmp(before.v,f.dynamics.u.v,sizeof(before.v))==0;
    const bool preserveUnit=preserveCompatible && samePacked && std::abs(norm-1.)<=16*std::numeric_limits<double>::epsilon();
    if(!preserveUnit)for(double& a:f.u.v)a/=norm;
    DynamicsPlan next{};next.u=packPoint(f.u);
    uint32_t used=0;
    auto include=[&](const Sedenion& v){for(int i=0;i<16;++i){
        if(!std::isfinite(v.v[i]))throw std::runtime_error("Nonfinite computational sampling coordinate");
        if(v.v[i]!=0.)used|=1u<<i;
    }};
    include(f.c0);include(f.e1);include(f.e2);include(f.q0);include(f.u);
    for(size_t k=0;k<count;++k)include(extraSamplingVectors[k]);
    next.dimension=2;
    for(int d:{2,4,8,16})if(!(used&~dynamicsMask(d))){next.dimension=d;break;}
    bool identity=fabsf(next.u.v[0])==1.f;
    for(int i=1;i<16;++i)identity=identity && next.u.v[i]==0.f;
    next.kernel=identity?DynamicsKernel::Square:next.dimension==2?DynamicsKernel::ComplexTensor:DynamicsKernel::Sandwich;
    if(preserveCompatible){
        const auto& old=f.dynamics;
        bool dimOK=(old.dimension==2||old.dimension==4||old.dimension==8||old.dimension==16) && !(used&~dynamicsMask(old.dimension));
        bool kernelOK=old.kernel==DynamicsKernel::Sandwich || (old.kernel==DynamicsKernel::Square && identity) ||
            (old.kernel==DynamicsKernel::ComplexTensor && old.dimension==2);
        if(!(dimOK && kernelOK && old.precision==DynamicsPrecision::FP32))
            throw std::runtime_error("Restored numerical kernel/dimension is incompatible with the computational subspace");
        next.dimension=old.dimension;next.kernel=old.kernel;
    }
    next.supportMask=dynamicsMask(next.dimension);
    next.tensorScale=float(double(next.u.v[0])*next.u.v[0]+double(next.u.v[1])*next.u.v[1]);
    bool basis8=next.u.v[0]==0.f&&next.u.v[1]==0.f&&next.u.v[9]==0.f&&next.u.v[10]==0.f;
    bool pair=next.u.v[8]==0.f&&next.u.v[9]==0.f;
    next.family=basis8?1:pair?(next.u.v[0]==0.f?2:3):0;
    next.fullLowerGrowth=identity?1.f:conservativeGrowth(next.u,false);
    next.lowerGrowth=identity?1.f:conservativeGrowth(next.u,next.dimension<=8);
    f.dynamics=next;
}
static Sedenion orbitStep(const Sedenion& q,const Sedenion& c,const Frame& f){
    const auto qp=packPoint(q),cp=packPoint(c);
    return unpackPoint(orbitStepPacked(qp,cp,pointDynamics(f.dynamics,cp,packPoint(f.q0))));
}
// Host replay resolves quantization and any retained-point fallback once.
// Generation, probes, replay and previews then share orbitStepPacked.
class HostOrbitCursor {
    SeedPoint c,q;
    DynamicsPlan plan;
public:
    HostOrbitCursor(const SeedPoint& point,const Frame& f):c(point),q(packPoint(f.q0)),plan(pointDynamics(f.dynamics,c,q)){}
    Sedenion advance(){q=orbitStepPacked(q,c,plan);return unpackPoint(q);}
};
// DYNAMICS-PREPARE-END

static constexpr const char* planeNames[]={"1,E1","1,E2","E1,E2","1+E1,E2+E3","1+E2,E1+E3","1,E8","TILTED E15,E1+E8","FAN PLANE"};
static constexpr const char* screenNames[]={"E1,1","E2,1","E1,E2","E2,E3","E1+E2,1+E3","E3,1","E8,1","E1+E8,TILTED E15","FAN PLANE"};
static constexpr const char* directionNames[]={"SEED AXIS 2","E1","E2","E3","E1+E2","E2+E3","E12","E3+E11","E15"};
static Frame makeFrame(const SedenionParams& p){
    const auto one=basisUnit(0),i=basisUnit(1),j=basisUnit(2),k=basisUnit(3);
    const auto oct=basisUnit(8),high=basisUnit(15);
    Sedenion fan{},cross{};
    for(int n=1;n<dimension;++n){
        fan.v[n]=(n%3==0?-1.:1.);
        cross.v[n]=(n%2==0?-1.:1.);
    }
    fan=unit(fan);
    cross=unit(cross-fan*dot(cross,fan));
    using Plane=std::pair<Sedenion,Sedenion>;
    const Plane parameters[]={{one,i},{one,j},{i,j},{unit(one+i),unit(j+k)},
        {unit(one+j),unit(i+k)},{one,oct},{unit(one+high*.38),unit(i+oct)},
        {unit(one+cross*.40),fan}};
    const Plane views[]={{i,one},{j,one},{i,j},{j,k},{unit(i+j),unit(one+k)},
        {k,one},{oct,one},{unit(i+oct),unit(one+high*.38)},{fan,unit(one+cross*.40)}};
    Frame f{};
    const auto& plane=parameters[p.parameterPlane];
    f.e1=plane.first;f.e2=plane.second;
    f.c0=f.e1*p.centerU+f.e2*p.centerV;
    Sedenion imag=f.e2;imag.v[0]=0;
    if(dot(imag,imag)>0)imag=unit(imag);
    const Sedenion offsets[]={imag,i,j,k,unit(i+j),unit(j+k),basisUnit(12),unit(k+basisUnit(11)),high};
    f.q0=one*p.offsetReal+offsets[p.offsetDirection]*p.offsetMagnitude;
    f.axes[0]=views[p.viewPlane].first;f.axes[1]=views[p.viewPlane].second;
    int count=2;
    for(int n=0;count<dimension && n<dimension;++n){
        Sedenion candidate=basisUnit(n);
        for(int pass=0;pass<2;++pass)for(int a=0;a<count;++a)
            candidate=candidate-f.axes[a]*dot(candidate,f.axes[a]);
        if(dot(candidate,candidate)>1e-16)f.axes[count++]=unit(candidate);
    }
    if(count!=dimension)throw std::runtime_error("Could not complete the sedenion camera basis");
    static constexpr double radii[]={2,4,8};
    f.bailout2=radii[p.radiusIndex]*radii[p.radiusIndex];
    return f;
}
static BRUHT_DYN uint64_t hash64(uint64_t x){
    x+=UINT64_C(0x9e3779b97f4a7c15);
    x=(x^(x>>30))*UINT64_C(0xbf58476d1ce4e5b9);
    x=(x^(x>>27))*UINT64_C(0x94d049bb133111eb);
    return x^(x>>31);
}
static double rand01(uint64_t x){return double(hash64(x)>>11)*(1.0/9007199254740992.0);}

// Stored seed, not a stored orbit. Replays are exact for this quantized c and the
// stored replay length. The immutable epoch pins the FP32 evaluator on all backends.

struct Seed {SeedPoint point;uint32_t escape;float weight,logPotential;uint32_t flags;};
static_assert(std::is_trivially_copyable<Seed>::value && sizeof(Seed)==80 && offsetof(Seed,escape)==64,"Seed layout must match the GPU and disk buffers");
// DYNAMICS-CLASSIFY-BEGIN
enum SeedFlags : uint32_t {
    SeedBoundCrossed=1u, SeedExcursion=2u, SeedReturned=4u, SeedIterationLimit=8u,
    SeedNumericalLimit=16u, SeedInteriorShortcut=32u, SeedPlanFallback=64u,
    SeedCycleClosed=128u // exact recurrence of the stored FP32 evaluator, not an escape certificate
};
static BRUHT_DYN bool dynInsideCritical(const SeedPoint& c,const SeedPoint& q0){
    if(dynNorm2(q0)!=0.f)return false;
    float im=0.f;for(int i=1;i<16;++i)im=dynFM(c.v[i],c.v[i],im);
    const float a=c.v[0]-.25f,r=dynFM(a,a,im),b=c.v[0]+1.f;
    return r*(r+a)<=.25f*im || dynFM(b,b,im)<=.0625f;
}
static BRUHT_DYN float dynRadius2(const SeedPoint& c,float configured,const DynamicsPlan& plan){
    if(!(plan.lowerGrowth>0.f))return 3.402823466e38f;
    const float C=sqrtf(dynNorm2(c)),m=plan.lowerGrowth;
    float radius=(1.f+sqrtf(1.f+4.f*m*C))/(2.f*m);
    radius*=1.00000762939453125f; // outward margin for FP32 evaluation
    return fmaxf(configured,radius*radius);
}
static BRUHT_DYN float dynPotential(SeedPoint q,const SeedPoint& c,unsigned N,int limit){
    const float C=sqrtf(dynNorm2(c));float value=float(N);
    for(int k=0;k<20;++k){
        const float n=dynNorm2(q);if(!(n>0.f)||!dynFinite(n))break;
        const float logR=.5f*logf(n);if(!(logR>0.f))break;
        value=float(N)-log2f(logR);
        const float delta=fminf(.25f,C/n);
        const float low=logR+log1pf(-delta),high=logR+log1pf(delta);
        if(low>0.f&&high>0.f){
            const float lo=float(N)-log2f(high),hi=float(N)-log2f(low);
            value=.5f*(lo+hi);if(hi-lo<.002f)break;
        }
        if(n>1.e30f)break;
        q=dynSquare(q,c);++N;
    }
    if(!dynFinite(value))value=float(N);
    return fminf(float(limit+32),fmaxf(0.f,value));
}
static BRUHT_DYN bool dynSamePoint(const SeedPoint& a,const SeedPoint& b){
    for(int i=0;i<16;++i){
#if defined(__CUDA_ARCH__)
        if(__float_as_uint(a.v[i])!=__float_as_uint(b.v[i]))return false;
#else
        uint32_t x,y;std::memcpy(&x,&a.v[i],sizeof(x));std::memcpy(&y,&b.v[i],sizeof(y));
        if(x!=y)return false;
#endif
    }
    return true;
}
// Brent's exact recurrence detector gives a cycle length. Recover its start
// using the same evaluator, then retain the transient and one cycle only.
// q0 is not normally drawn: a cycle starting at q0 must include its later
// return once. No distance tolerance or camera-dependent stopping rule is used.
static BRUHT_DYN unsigned dynCyclePrefix(const SeedPoint& q0,const SeedPoint& c,const DynamicsPlan& plan,
                                        unsigned period,unsigned budget){
    if(!period||period>budget)return 0;
    SeedPoint a=q0,b=q0;
    for(unsigned j=0;j<period;++j)b=orbitStepPacked(b,c,plan);
    unsigned start=0;
    while(!dynSamePoint(a,b)&&start<budget){a=orbitStepPacked(a,c,plan);b=orbitStepPacked(b,c,plan);++start;}
    if(start==budget||period>budget-start)return 0;
    return start?start+period-1:period;
}
static BRUHT_DYN Seed classifySeed(const SeedPoint& point,float weight,const SeedPoint& q0,DynamicsPlan original,float bailout2,int limit,int minimum){
    Seed out{};out.point=point;out.weight=weight;
    const DynamicsPlan plan=pointDynamics(original,point,q0);
    if(plan.dimension!=original.dimension)out.flags|=SeedPlanFallback;
    const bool square=plan.kernel==DynamicsKernel::Square;
    if(square && dynInsideCritical(point,q0)){out.flags|=SeedInteriorShortcut;return out;}
    const float radius2=dynRadius2(point,bailout2,plan);
    SeedPoint q=q0,cycleAnchor=q0;unsigned cyclePower=1,cycleLength=0;
    bool outside=dynNorm2(q0)>bailout2;
    if(outside)out.flags|=SeedExcursion;
    const int budget=limit>0?limit:0;
    for(int k=0;k<budget;++k){
        const float before=dynNorm2(q);
        // This is a numerical stop, never an escape claim. It also prevents
        // the cubic intermediate from overflowing along an annihilator.
        if(!dynFinite(before)||before>1.e30f){out.flags|=SeedNumericalLimit;out.escape=square?0u:unsigned(k);return out;}
        const SeedPoint next=orbitStepPacked(q,point,plan);
        const float norm=dynNorm2(next);
        if(!dynFinite(norm)){out.flags|=SeedNumericalLimit;out.escape=square?0u:unsigned(k);return out;}
        q=next;
        if(norm>bailout2){out.flags|=SeedExcursion;outside=true;}
        else if(outside){out.flags|=SeedReturned;outside=false;}
        if(plan.lowerGrowth>0.f && norm>radius2){
            out.flags|=SeedBoundCrossed;
            if(k+1>=(square?minimum:2))out.escape=unsigned(k);
            if(square)out.logPotential=dynPotential(q,point,unsigned(k+1),budget);
            return out;
        }
        if(!square){
            ++cycleLength;
            if(dynSamePoint(q,cycleAnchor)){
                const unsigned prefix=dynCyclePrefix(q0,point,plan,cycleLength,unsigned(budget));
                if(prefix){out.flags|=SeedCycleClosed;out.escape=prefix;return out;}
            }
            if(cycleLength==cyclePower){
                cycleAnchor=q;cycleLength=0;
                cyclePower=cyclePower>unsigned(budget)/2?unsigned(budget):cyclePower*2;
            }
        }
    }
    out.flags|=SeedIterationLimit;
    // Twisted maps are finite-horizon observations, including large excursions
    // and returns. No square-map potential is assigned to them.
    if(!square)out.escape=unsigned(budget);
    return out;
}
// DYNAMICS-CLASSIFY-END
// DYNAMICS-STATIC-BEGIN
#if defined(__CUDACC__) || defined(BRUHT_DYNAMICS_TEST)
template<int Dim>
static BRUHT_DYN float dynNormStatic(const SeedPoint& q){
    float norm=0.f;
    for(int k=0;k<Dim;++k){
        const int j=(Dim==8 && k>=4)?k+4:k;
        norm=dynFM(q.v[j],q.v[j],norm);
    }
    return norm;
}
template<int Kernel,int Dim,int Family>
static BRUHT_DYN SeedPoint orbitStepStatic(const SeedPoint& q,const SeedPoint& c,const DynamicsPlan& p){
    if constexpr(Kernel==0)return dynSquare(q,c);
    else if constexpr(Kernel==2){
        SeedPoint r{};r.v[0]=c.v[0];r.v[1]=c.v[1];
        r.v[0]=dynFM(p.tensorScale,q.v[0]*q.v[0],r.v[0]);
        r.v[0]=dynFM(-p.tensorScale,q.v[1]*q.v[1],r.v[0]);
        r.v[1]=dynFM(2.f*p.tensorScale,q.v[0]*q.v[1],r.v[1]);
        return r;
    }else if constexpr(Dim==2)return dynCanonical2(q,c,p.u);
    else if constexpr(Dim==4)return dynCanonical4(q,c,p.u);
    else if constexpr(Dim==8)return dynCanonical8(q,c,p.u);
    else if constexpr(Family==1)return dynBasis16(q,c,p.u);
    else if constexpr(Family==2)return dynZero16(q,c,p.u);
    else if constexpr(Family==3)return dynNearZero16(q,c,p.u);
    else return dynCanonical16(q,c,p.u);
}
template<int Kernel,int Dim,int Family>
static BRUHT_DYN unsigned dynCyclePrefixStatic(const SeedPoint& q0,const SeedPoint& c,const DynamicsPlan& plan,
                                              unsigned period,unsigned budget){
    if(!period||period>budget)return 0;
    SeedPoint a=q0,b=q0;
    for(unsigned j=0;j<period;++j)b=orbitStepStatic<Kernel,Dim,Family>(b,c,plan);
    unsigned start=0;
    while(!dynSamePoint(a,b)&&start<budget){
        a=orbitStepStatic<Kernel,Dim,Family>(a,c,plan);
        b=orbitStepStatic<Kernel,Dim,Family>(b,c,plan);++start;
    }
    if(start==budget||period>budget-start)return 0;
    return start?start+period-1:period;
}
template<int Kernel,int Dim,int Family>
static BRUHT_DYN Seed classifySeedStatic(const SeedPoint& point,float weight,const SeedPoint& q0,DynamicsPlan original,float bailout2,int limit,int minimum){
    Seed out{};out.point=point;out.weight=weight;
    const DynamicsPlan plan=pointDynamics(original,point,q0);
    if(plan.dimension!=original.dimension)out.flags|=SeedPlanFallback;
    constexpr bool square=Kernel==0;
    if(square && dynInsideCritical(point,q0)){out.flags|=SeedInteriorShortcut;return out;}
    const float radius2=dynRadius2(point,bailout2,plan);
    SeedPoint q=q0,cycleAnchor=q0;unsigned cyclePower=1,cycleLength=0;
    bool outside=dynNormStatic<Dim>(q0)>bailout2;
    if(outside)out.flags|=SeedExcursion;
    const int budget=limit>0?limit:0;
    for(int k=0;k<budget;++k){
        const float before=dynNormStatic<Dim>(q);
        // This is a numerical stop, never an escape claim. It also prevents
        // the cubic intermediate from overflowing along an annihilator.
        if(!dynFinite(before)||before>1.e30f){out.flags|=SeedNumericalLimit;out.escape=square?0u:unsigned(k);return out;}
        const SeedPoint next=orbitStepStatic<Kernel,Dim,Family>(q,point,plan);
        const float norm=dynNormStatic<Dim>(next);
        if(!dynFinite(norm)){out.flags|=SeedNumericalLimit;out.escape=square?0u:unsigned(k);return out;}
        q=next;
        if(norm>bailout2){out.flags|=SeedExcursion;outside=true;}
        else if(outside){out.flags|=SeedReturned;outside=false;}
        if(plan.lowerGrowth>0.f && norm>radius2){
            out.flags|=SeedBoundCrossed;
            if(k+1>=(square?minimum:2))out.escape=unsigned(k);
            if(square)out.logPotential=dynPotential(q,point,unsigned(k+1),budget);
            return out;
        }
        if constexpr(!square){
            ++cycleLength;
            if(dynSamePoint(q,cycleAnchor)){
                const unsigned prefix=dynCyclePrefixStatic<Kernel,Dim,Family>(q0,point,plan,cycleLength,unsigned(budget));
                if(prefix){out.flags|=SeedCycleClosed;out.escape=prefix;return out;}
            }
            if(cycleLength==cyclePower){
                cycleAnchor=q;cycleLength=0;
                cyclePower=cyclePower>unsigned(budget)/2?unsigned(budget):cyclePower*2;
            }
        }
    }
    out.flags|=SeedIterationLimit;
    // Twisted maps are finite-horizon observations, including large excursions
    // and returns. No square-map potential is assigned to them.
    if(!square)out.escape=unsigned(budget);
    return out;
}
#endif
// DYNAMICS-STATIC-END

static Sedenion parameter(const Seed& s){
    Sedenion result;
    std::copy_n(s.point.v,dimension,result.v);
    return result;
}
static uint64_t seedSalt(const Seed& s){
    uint64_t salt=s.escape;
    for(int i=0;i<dimension;i+=2){
        uint32_t a,b;
        std::memcpy(&a,&s.point.v[i],4);std::memcpy(&b,&s.point.v[i+1],4);
        salt=hash64(salt^(uint64_t(a)<<32)^b);
    }
    return salt;
}
// A radius alone is not an escape certificate for arbitrary sedenion c.
// The square identity gives |q^2|=|q|^2 even for sedenions.
// For C=|c|, r^2-C>r whenever r>(1+sqrt(1+4C))/2, so the
// sedenion norm is then strictly increasing forever. Respect the user's
// bailout radius as an additional (not weaker) requirement.
static double proposalEscapeRadius(Sedenion c,double configuredBailout2){
    const double C=std::sqrt(dot(c,c));
    const double growth=0.5*(1.0+std::sqrt(1.0+4.0*C));
    return std::max(std::sqrt(configuredBailout2),growth);
}
static bool proposalRadiusCrossed(Sedenion q,double certifiedRadius2){
    return dot(q,q)>certifiedRadius2;
}
// Escape-rate potential: G=lim 2^(-N) log|q_N|, lambda=-log2(G).
// Once r>|growth radius|, future radii increase. Because
//  r_k^2-C <= r_(k+1) <= r_k^2+C,
// the entire infinite future potential belongs to this interval:
//  N-log2(log(r)+log1p(C/r^2)) <= lambda <=
//  N-log2(log(r)+log1p(-C/r^2)).
// The proposal uses the midpoint when the analytic interval is narrow enough.
// Refinement has a finite guard; its fallback is only a sampling-weight
// estimate and is never stored as a candidate's orbit potential.
static constexpr double PROPOSAL_POTENTIAL_TOL=1e-3;
// Very early escapes draw conspicuous short streaks without enough structure.
// Keep this an admission policy, NOT an approximation to histogram bookkeeping.
static constexpr int MIN_ESCAPE_STEPS=32;
static bool classicDynamics(const Frame& f){
    return f.dynamics.kernel==DynamicsKernel::Square && dot(f.q0,f.q0)==0 && dot(f.c0,f.c0)==0 && f.e1.v[0]==1 && f.e2.v[1]==1 && f.bailout2==4;
}
static int minEscape(const Frame& f){return f.dynamics.kernel!=DynamicsKernel::Square||classicDynamics(f)?2:MIN_ESCAPE_STEPS;}
static double proposalPotential(Sedenion q,Sedenion c,uint32_t N){
    const double C=std::sqrt(dot(c,c));
    const double growth=0.5*(1.0+std::sqrt(1.0+4.0*C));
    for(int refinement=0;refinement<32;++refinement){
        const double r2=dot(q,q);
        const double r=std::sqrt(r2);
        if(!(r>growth) || !std::isfinite(r))
            throw std::runtime_error("Potential estimation requires certified escape");
        const double logR=std::log(r);
        const double delta=C/r2;
        const double lowLog=logR+std::log1p(-delta);
        const double highLog=logR+std::log1p(delta);
        if(!(lowLog>0.0) || !(highLog>0.0))
            throw std::runtime_error("Invalid certified potential interval");
        const double lambdaLo=double(N)-std::log2(highLog);
        const double lambdaHi=double(N)-std::log2(lowLog);
        if(lambdaHi-lambdaLo<=2.0*PROPOSAL_POTENTIAL_TOL)
            return 0.5*(lambdaLo+lambdaHi);
        // At this point the radius is usually modest. Extremely large radii
        // will necessarily pass the above bound before a square can overflow.
        q=proposalSquareStep(q,c);
        ++N;
    }
    const double r2=dot(q,q);
    return std::isfinite(r2)&&r2>1.?double(N)-std::log2(.5*std::log(r2)):double(N);
}
// Potential moments now use a linear 1/16-unit encoding, not log-compressed potential.
// Only the startup loader needs ImageMagick or ONNX Runtime. The generation
// thread and the GPU consume an immutable, normalized image-space quadtree.
namespace image_seed {
constexpr int maxLevel=9;
constexpr int rasterSide=1<<maxLevel;
struct Raster {
    int w,h,channels;
    std::vector<float> data;
    Raster(int width,int height,int count=1):
        w(width),h(height),channels(count),data(size_t(width)*height*count){}
};

// Integrate pixel footprints on each shrinking axis, interpolate pixel centers
// on an expanding axis. Mixed resizes (e.g. a panorama to a square) need both.
static Raster resizeAxis(const Raster& src,int length,bool horizontal){
    const int from=horizontal?src.w:src.h;
    Raster dst(horizontal?length:src.w,horizontal?src.h:length,src.channels);
    const double ratio=double(from)/length;
    for(int i=0;i<length;++i){
        double a=i*ratio,b=(i+1)*ratio;
        int first,last;
        if(length>=from){
            a=std::clamp((i+.5)*ratio-.5,0.,double(from-1));
            first=int(a);last=std::min(first+1,from-1);
        }else{first=int(a);last=std::min(int(std::ceil(b))-1,from-1);}
        for(int k=first;k<=last;++k){
            const float weight=float(length>=from ? 1.-std::abs(k-a)
                : (std::min(b,k+1.)-std::max(a,double(k)))/ratio);
            const int lines=horizontal?src.h:src.w;
            for(int j=0;j<lines;++j){
                const size_t in=size_t(horizontal?j*src.w+k:k*src.w+j)*src.channels;
                const size_t out=size_t(horizontal?j*dst.w+i:i*dst.w+j)*src.channels;
                for(int c=0;c<src.channels;++c)dst.data[out+c]+=weight*src.data[in+c];
            }
        }
    }
    return dst;
}
static Raster resize(const Raster& src,int w,int h){
    if(w==src.w)return h==src.h?src:resizeAxis(src,h,false);
    if(h==src.h)return resizeAxis(src,w,true);
    // Shrink before enlarging to bound working memory on panoramas.
    if(w<src.w || h>=src.h)return resizeAxis(resizeAxis(src,w,true),h,false);
    return resizeAxis(resizeAxis(src,h,false),w,true);
}

#ifdef USE_IMAGE
static Raster readImage(const std::string& path,bool depth){
    struct MagickLifetime {
        MagickLifetime(){MagickWandGenesis();}
        ~MagickLifetime(){MagickWandTerminus();}
    };
    static MagickLifetime magick;
    using Wand=std::unique_ptr<MagickWand,decltype(&DestroyMagickWand)>;
    Wand wand(NewMagickWand(),DestroyMagickWand);
    if(!wand)throw std::bad_alloc();
    auto checked=[&](MagickBooleanType ok){
        if(ok==MagickFalse){
            ExceptionType severity;
            char* message=MagickGetException(wand.get(),&severity);
            std::string why=message?message:"decoder failed";
            if(message)MagickRelinquishMemory(message);
            throw std::runtime_error(path+": "+why);
        }
    };
    auto closeFile=[](FILE* f){std::fclose(f);};
    std::unique_ptr<FILE,decltype(closeFile)> input(std::fopen(path.c_str(),"rb"),closeFile);
    if(!input)throw std::runtime_error("Cannot open image "+path);
    checked(MagickReadImageFile(wand.get(),input.get()));
    checked(MagickSetIteratorIndex(wand.get(),0));
    checked(MagickAutoOrientImage(wand.get()));
    if(!depth)checked(MagickTransformImageColorspace(wand.get(),sRGBColorspace));
    size_t w=MagickGetImageWidth(wand.get()),h=MagickGetImageHeight(wand.get());
    if(!w||!h)throw std::runtime_error("Empty image "+path);
    // Bound the working RGB raster to
    // 2048 on the long edge, while keeping its original orientation and aspect.
    const double scale=std::min(1.,2048./double(std::max(w,h)));
    int targetW=std::max(1,int(std::lround(w*scale)));
    int targetH=std::max(1,int(std::lround(h*scale)));
    if(w!=size_t(targetW)||h!=size_t(targetH))
        checked(MagickScaleImage(wand.get(),targetW,targetH));
    Raster out(targetW,targetH,depth?1:3);
    if(depth){
        checked(MagickExportImagePixels(wand.get(),0,0,out.w,out.h,"R",FloatPixel,out.data.data()));
    }else{
        // Composite transparent pixels on black before depth inference and image analysis.
        std::vector<float> rgba(size_t(out.w)*4);
        auto channel=[](float v){return std::isfinite(v)?std::clamp(v,0.f,1.f):0.f;};
        for(int y=0;y<out.h;++y){
            checked(MagickExportImagePixels(wand.get(),0,y,out.w,1,"RGBA",FloatPixel,rgba.data()));
            for(int x=0;x<out.w;++x){
                const float a=channel(rgba[4*x+3]);
                for(int c=0;c<3;++c)out.data[(y*out.w+x)*3+c]=a*channel(rgba[4*x+c]);
            }
        }
    }
    return out;
}
#else
static Raster readImage(const std::string&,bool){
    throw std::runtime_error("Image mode requires a build with -DUSE_IMAGE and MagickWand, or -DUSE_ONNX with both libraries.");
}
#endif
static Raster luminance(const Raster& rgb){
    Raster gray(rgb.w,rgb.h);
    for(size_t i=0;i<gray.data.size();++i)
        gray.data[i]=.2126f*rgb.data[i*3]+.7152f*rgb.data[i*3+1]+.0722f*rgb.data[i*3+2];
    return gray;
}
static Raster sobel(const Raster& gray){
    Raster e(gray.w,gray.h);
    auto at=[&](int x,int y){return gray.data[size_t(std::clamp(y,0,gray.h-1))*gray.w+std::clamp(x,0,gray.w-1)];};
    for(int y=0;y<gray.h;++y)for(int x=0;x<gray.w;++x){
        const float gx=(at(x+1,y-1)-at(x-1,y-1))+2*(at(x+1,y)-at(x-1,y))+(at(x+1,y+1)-at(x-1,y+1));
        const float gy=(at(x-1,y+1)-at(x-1,y-1))+2*(at(x,y+1)-at(x,y-1))+(at(x+1,y+1)-at(x+1,y-1));
        e.data[size_t(y)*gray.w+x]=std::hypot(gx,gy);
    }
    return e;
}

#ifdef USE_ONNX
template<class T> class OrtOwner {
    T* p=nullptr;
    void (ORT_API_CALL *release)(T*);
public:
    explicit OrtOwner(void (ORT_API_CALL *fn)(T*)):release(fn){}
    ~OrtOwner(){if(p)release(p);}
    OrtOwner(const OrtOwner&)=delete;
    OrtOwner& operator=(const OrtOwner&)=delete;
    T* get()const{return p;}
    T** put(){return &p;}
};
static Raster inferDepth(const Raster& rgb,const std::filesystem::path& model){
    const OrtApi* api=OrtGetApiBase()->GetApi(ORT_API_VERSION);
    if(!api)throw std::runtime_error("ONNX Runtime version does not match build headers");
    auto check=[&](OrtStatus* status){
        if(status){
            std::string msg=api->GetErrorMessage(status);
            api->ReleaseStatus(status);throw std::runtime_error("Depth model: "+msg);
        }
    };
    OrtOwner<OrtEnv> env(api->ReleaseEnv);
    OrtOwner<OrtSessionOptions> opts(api->ReleaseSessionOptions);
    OrtOwner<OrtSession> session(api->ReleaseSession);
    check(api->CreateEnv(ORT_LOGGING_LEVEL_WARNING,"sedonibruht-depth",env.put()));
    check(api->CreateSessionOptions(opts.put()));
    check(api->SetIntraOpNumThreads(opts.get(),int(std::clamp(std::thread::hardware_concurrency(),1u,4u))));
    check(api->SetSessionGraphOptimizationLevel(opts.get(),ORT_ENABLE_ALL));
    check(api->CreateSession(env.get(),model.c_str(),opts.get(),session.put()));
    OrtOwner<OrtTypeInfo> inputType(api->ReleaseTypeInfo);
    check(api->SessionGetInputTypeInfo(session.get(),0,inputType.put()));
    const OrtTensorTypeAndShapeInfo* info=nullptr;
    check(api->CastTypeInfoToTensorInfo(inputType.get(),&info));
    size_t rank=0;
    if(info)check(api->GetDimensionsCount(info,&rank));
    if(rank!=4)throw std::runtime_error("Depth model needs an NCHW RGB input");
    int64_t dims[4];
    check(api->GetDimensions(info,dims,4));
    if((dims[0]>0&&dims[0]!=1)||(dims[1]>0&&dims[1]!=3)||dims[2]>2048||dims[3]>2048)
        throw std::runtime_error("Unsupported depth model input shape");
    const double aspect=double(rgb.w)/rgb.h;
    auto patches=[](double n){return 14*std::clamp(int(std::lround(std::min(2048.,n)/14.)),1,146);};
    const int w=dims[3]>0?int(dims[3]):patches(dims[2]>0?dims[2]*aspect:518*std::min(1.,aspect));
    const int h=dims[2]>0?int(dims[2]):patches(dims[3]>0?dims[3]/aspect:518*std::min(1.,1/aspect));
    int iw=w,ih=h;
    if(dims[3]>0 || dims[2]>0){
        iw=std::clamp(int(std::lround(std::min(double(w),h*aspect))),1,w);
        ih=std::clamp(int(std::lround(std::min(double(h),w/aspect))),1,h);
    }
    const int left=(w-iw)/2,top=(h-ih)/2;
    auto small=resize(rgb,iw,ih);
    const size_t plane=size_t(w)*h;
    std::vector<float> input(3*plane);
    constexpr float means[]={.485f,.456f,.406f},dev[]={.229f,.224f,.225f};
    for(int y=0;y<ih;++y)for(int x=0;x<iw;++x)for(int c=0;c<3;++c)
        input[c*plane+(y+top)*w+x+left]=(small.data[3*(y*iw+x)+c]-means[c])/dev[c];
    const int64_t shape[]{1,3,h,w};
    OrtOwner<OrtMemoryInfo> mem(api->ReleaseMemoryInfo);
    OrtOwner<OrtValue> value(api->ReleaseValue),out(api->ReleaseValue);
    check(api->CreateCpuMemoryInfo(OrtArenaAllocator,OrtMemTypeDefault,mem.put()));
    check(api->CreateTensorWithDataAsOrtValue(mem.get(),input.data(),input.size()*sizeof(float),
                                               shape,4,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,value.put()));
    const char* inName="pixel_values";const char* outName="predicted_depth";
    const OrtValue* arg=value.get();
    check(api->Run(session.get(),nullptr,&inName,&arg,1,&outName,1,out.put()));
    OrtOwner<OrtTensorTypeAndShapeInfo> result(api->ReleaseTensorTypeAndShapeInfo);
    check(api->GetTensorTypeAndShape(out.get(),result.put()));
    check(api->GetDimensionsCount(result.get(),&rank));
    ONNXTensorElementDataType dtype;
    check(api->GetTensorElementType(result.get(),&dtype));
    if((rank!=3&&rank!=4)||dtype!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
        throw std::runtime_error("Depth output must be float [1,H,W] or [1,1,H,W]");
    check(api->GetDimensions(result.get(),dims,rank));
    if(dims[0]!=1||(rank==4&&dims[1]!=1)||dims[rank-2]<1||dims[rank-2]>4096||dims[rank-1]<1||dims[rank-1]>4096)
        throw std::runtime_error("Invalid depth output dimensions");
    const int ow=int(dims[rank-1]),oh=int(dims[rank-2]);
    auto bound=[](int n,int pixels,int total){return int(std::lround(double(n)*pixels/total));};
    const int x0=std::min(ow-1,bound(left,ow,w)),y0=std::min(oh-1,bound(top,oh,h));
    Raster depth(std::max(1,bound(left+iw,ow,w)-x0),std::max(1,bound(top+ih,oh,h)-y0));
    void* raw=nullptr;check(api->GetTensorMutableData(out.get(),&raw));
    for(int y=0;y<depth.h;++y)
        std::copy_n(static_cast<const float*>(raw)+(y+y0)*ow+x0,depth.w,depth.data.begin()+y*depth.w);
    return depth;
}
#endif

static void normalizeDepth(Raster& map,bool invert,bool inferred){
    std::vector<float> values;
    for(float v:map.data)if(std::isfinite(v))values.push_back(v);
    if(values.empty())throw std::runtime_error("Depth map contains no finite values");
    std::sort(values.begin(),values.end());
    size_t trim=inferred?(values.size()-1)/100:0;
    float low=values[trim],high=values[values.size()-1-trim];
    if(high<=low){low=values.front();high=values.back();}
    for(float& v:map.data){
        v=(high>low && std::isfinite(v))?float(std::clamp((double(v)-low)/(double(high)-low),0.,1.)):.5f;
        if(invert)v=1.f-v;
    }
}

// Four equal quadrants give at most two bits of information about intensity.
// Keep bin edges fixed across the parent and all its children.
constexpr int histogramBins=32;
using Histogram=std::array<int,histogramBins>;
static int intensityBin(float value){
    return std::clamp(int(std::floor(value*histogramBins+1.e-6f)),0,histogramBins-1);
}
static const std::vector<double>& countLogCount(){
    static const auto table=[]{
        std::vector<double> terms(rasterSide*rasterSide+1);
        for(size_t n=1;n<terms.size();++n)terms[n]=n*std::log2(double(n));
        return terms;
    }();
    return table;
}
// H(parent) - mean(H(child)) = 2 + (sum child n log2 n - sum parent n log2 n)/area.
static double splitGain(double childMinusParentTerms,int area){
    const double bits=2.+childMinusParentTerms/area;
    return bits<1.e-12?0.:std::min(2.,bits);
}

// One integral image per occupied intensity bin, reused in turn. Move a full
// even-sized window inside the raster at its borders so quadrants stay equal.
static Raster localGain(const Raster& gray,int window){
    const auto grid=resize(gray,rasterSide,rasterSide);
    const int side=rasterSide,stride=side+1,half=window/2;
    std::vector<unsigned char> bins(grid.data.size());
    std::array<bool,histogramBins> present{};
    for(size_t i=0;i<bins.size();++i){
        bins[i]=static_cast<unsigned char>(intensityBin(grid.data[i]));
        present[bins[i]]=true;
    }
    // Index each distinct window once, including the windows shared by border pixels.
    const int positions=side-window+1;
    std::vector<double> delta(size_t(positions)*positions,0.);
    std::vector<int> integral(size_t(stride)*stride);
    const auto& terms=countLogCount();
    for(int bin=0;bin<histogramBins;++bin){
        if(!present[bin])continue;
        for(int y=0;y<side;++y){
            int run=0;
            for(int x=0;x<side;++x){
                run+=bins[y*side+x]==bin;
                integral[(y+1)*stride+x+1]=integral[y*stride+x+1]+run;
            }
        }
        for(int y=0;y<positions;++y){
            const int* top=integral.data()+y*stride;
            const int* mid=top+half*stride;
            const int* bot=mid+half*stride;
            for(int x=0;x<positions;++x){
                const int x1=x+half,x2=x+window;
                const int a=(mid[x1]-top[x1])-(mid[x]-top[x]);
                const int b=(mid[x2]-top[x2])-(mid[x1]-top[x1]);
                const int c=(bot[x1]-mid[x1])-(bot[x]-mid[x]);
                const int d=(bot[x2]-mid[x2])-(bot[x1]-mid[x1]);
                delta[y*positions+x]+=terms[a]+terms[b]+terms[c]+terms[d]-terms[a+b+c+d];
            }
        }
    }
    Raster gain(side,side);
    for(int y=0;y<side;++y)for(int x=0;x<side;++x){
        const int left=std::clamp(x-half,0,positions-1),top=std::clamp(y-half,0,positions-1);
        gain.data[y*side+x]=float(splitGain(delta[top*positions+left],window*window));
    }
    return gain;
}

// A tile retains its mean sampling weight and the shallowest significant split
// in its subtree. This lets an adjustable level cap reveal fine structure even
// when the parent quadrants have identical histograms.
struct Tile {float mean; int firstSplit;};
struct Pyramid {
    std::array<std::vector<Tile>,maxLevel+1> levels;
    Pyramid(const Raster& field,double threshold){
        const auto grid=resize(field,rasterSide,rasterSide);
        const float peak=*std::max_element(grid.data.begin(),grid.data.end());
        for(int level=0;level<=maxLevel;++level)levels[level].resize(1u<<(2*level));
        const auto& terms=countLogCount();
        // Histograms are temporary during this postorder traversal; only the
        // mean and split decision at each node survive startup.
        auto build=[&](auto&& self,int level,int x,int y,Histogram& counts)->double{
            const int side=1<<level,index=y*side+x;
            auto& tile=levels[level][index];
            tile={0,maxLevel};
            if(level==maxLevel){
                tile.mean=peak>0?grid.data[index]/peak:0;
                ++counts[intensityBin(tile.mean)];
                return 0.; // a singleton contributes 1*log2(1)
            }
            double children=0;
            for(int dy=0;dy<2;++dy)for(int dx=0;dx<2;++dx){
                const int cx=2*x+dx,cy=2*y+dy;
                Histogram child{};
                children+=self(self,level+1,cx,cy,child);
                const auto& childTile=levels[level+1][cy*(2*side)+cx];
                tile.mean+=.25f*childTile.mean;
                tile.firstSplit=std::min(tile.firstSplit,childTile.firstSplit);
                for(int k=0;k<histogramBins;++k)counts[k]+=child[k];
            }
            double parent=0;
            for(int count:counts)parent+=terms[count];
            const int area=1<<(2*(maxLevel-level));
            if(splitGain(children-parent,area)>threshold)tile.firstSplit=level;
            return parent;
        };
        Histogram root{};
        build(build,0,0,0,root);
    }
};
struct PackedCell {float x,y,size,cdf;};
using Atlas=std::vector<PackedCell>;
struct Fields {
    Pyramid detail,depth;
    const bool hasDepth;
    Fields(const Raster& detailMap,const Raster& depthMap,bool has,double threshold):
        detail(detailMap,threshold),depth(depthMap,threshold),hasDepth(has){}
    std::shared_ptr<const Atlas> atlas(int depthLevel,double depthMix)const{
        auto out=std::make_shared<Atlas>();
        const double detailMean=detail.levels[0][0].mean,depthMean=depth.levels[0][0].mean;
        double cumulative=0;
        auto visit=[&](auto&& self,int level,int x,int y,Tile e,Tile d)->void{
            const bool splitDetail=depthMix<1 && e.firstSplit<maxLevel;
            const bool splitDepth=depthMix>0 && d.firstSplit<depthLevel;
            if(splitDetail || splitDepth){
                for(int dy=0;dy<2;++dy)for(int dx=0;dx<2;++dx){
                    const int cx=2*x+dx,cy=2*y+dy;
                    const int i=cy*(2<<level)+cx;
                    self(self,level+1,cx,cy,splitDetail?detail.levels[level+1][i]:e,
                         splitDepth?depth.levels[level+1][i]:d);
                }
            }else{
                const float size=1.f/(1<<level);
                const double detailDensity=detailMean>0?e.mean/detailMean:1.;
                const double depthDensity=depthMean>0?d.mean/depthMean:1.;
                const double density=.02+.98*((1.-depthMix)*detailDensity+depthMix*depthDensity);
                const float mass=float(size*size*density);
                cumulative+=mass;
                out->push_back({x*size,y*size,size,mass});
            }
        };
        visit(visit,0,0,0,detail.levels[0][0],depth.levels[0][0]);
        double prefix=0;
        for(auto& cell:*out){prefix+=cell.cdf;cell.cdf=float(prefix/cumulative);}
        out->back().cdf=1;
        return out;
    }
};

static std::shared_ptr<const Fields> load(const std::string& image,const std::string& map,
                                          std::string model,bool invert,bool requireDepth,bool useSobel,
                                          int window,double threshold){
    Raster rgb=readImage(image,false),depth(1,1);
    if(!map.empty())depth=readImage(map,true);
    else{
#ifdef USE_ONNX
        if(model.empty() && std::filesystem::is_regular_file("depth-anything-v2-small.onnx"))
            model="depth-anything-v2-small.onnx";
        if(!model.empty())depth=inferDepth(rgb,std::filesystem::u8path(model));
        else if(requireDepth)throw std::runtime_error("Depth weights missing. Supply --depth-model FILE, --depth-map FILE, or --depth-mix 0 for image detail alone.");
#else
        if(requireDepth || !model.empty())throw std::runtime_error("Automatic depth requires a build with -DUSE_ONNX and libonnxruntime. Supply --depth-map FILE or --depth-mix 0 for image detail alone.");
#endif
    }
    normalizeDepth(depth,invert,map.empty());
    std::cout<<"Seed image "<<image<<" ("<<rgb.w<<" x "<<rgb.h<<"), depth "
             <<(map.empty()?(model.empty()?"off":model):map)<<" ("<<depth.w<<" x "<<depth.h<<")\n";
    const auto gray=luminance(rgb);
    auto detailMap=useSobel?sobel(gray):localGain(gray,window);
    std::cout<<"Seed detail: "<<(useSobel?"Sobel magnitude":"local entropy gain");
    if(!useSobel)std::cout<<" ("<<window<<" x "<<window<<", "<<histogramBins<<" bins, peak "
                          <<*std::max_element(detailMap.data.begin(),detailMap.data.end())<<" bits)";
    std::cout<<", quadtree split threshold "<<threshold<<" bits\n";
    return std::make_shared<const Fields>(detailMap,depth,!map.empty()||!model.empty(),threshold);
}
} // namespace image_seed

// A uniform point of the unit square maps to uniform AREA in either domain.
// Disk uses the concentric square-to-disk map; no rejection or density Jacobian
// is needed. The classical disk covers all c with a visit inside radius two.
enum class SampleDomain : uint32_t { Rectangle=0, Disk=1, ClassicDisk=2, CameraPotential=3, Image=4 };
static const char* domainName(SampleDomain d){return d==SampleDomain::Image?"IMAGE":d==SampleDomain::CameraPotential?"CAMERA EQUIPOTENTIAL":d==SampleDomain::Rectangle?"RECTANGLE":d==SampleDomain::ClassicDisk?"R2 DISK":"DISK";}
static std::pair<double,double> parameterFromUnitSquare(double x,double y,SampleDomain domain){
    if(domain==SampleDomain::Rectangle) return {-2.0+3.0*x,-1.5+3.0*y};
    const double sx=2.0*x-1.0, sy=2.0*y-1.0;
    const double center=domain==SampleDomain::ClassicDisk?0.0:-0.5;
    if(sx==0.0 && sy==0.0)return {center,0.0};
    double r,theta;
    if(std::abs(sx)>std::abs(sy)){
        r=sx;
        theta=(PI/4.0)*(sy/sx);
    }else{
        r=sy;
        theta=(PI/2.0)-(PI/4.0)*(sx/sy);
    }
    const double diskRadius=domain==SampleDomain::ClassicDisk?2.0:std::sqrt(9.0/PI);
    return {center+diskRadius*r*std::cos(theta),diskRadius*r*std::sin(theta)};
}
// Multiresolution quadtree atlas of the discrete sedenion escape potential.
// Cell probabilities integrate the piecewise-constant density over their
// actual areas. The renderer intentionally gives more samples to visible structure.
class PotentialProposal {
    struct Cell {
        double x,y,size,lambda,bias,variation,priority;
        bool escaped,uncertain;
    };
    std::vector<Cell> leaves;
    std::vector<double> cdf,prob,baseProb,observed,observedCount;
    
    bool enabled=true;
    SampleDomain domain=SampleDomain::Disk;
    static constexpr int Base=24;
    static constexpr size_t MaxLeaves=8190;
    static constexpr int MaxLevel=6;
    static constexpr double Alpha=.5;
    static std::pair<double,bool> estimate(const Frame& f,int maxIter,double x,double y,SampleDomain domain){
        if(f.dynamics.kernel!=DynamicsKernel::Square)return {0.0,false};
        const auto [u,v]=parameterFromUnitSquare(x,y,domain);
        const Sedenion c=f.c0+f.e1*u+f.e2*v;
        Sedenion q=f.q0;
        const int iterations=std::min(maxIter,512);
        const double radius=proposalEscapeRadius(c,f.bailout2);
        const double threshold2=radius*radius;
        for(int n=0;n<iterations;++n){
            q=proposalSquareStep(q,c);
            if(proposalRadiusCrossed(q,threshold2))
                return {proposalPotential(q,c,uint32_t(n+1)),true};
        }
        return {0.0,false};
    }
    static Cell makeCell(const Frame& f,int maxIter,double x,double y,double size,SampleDomain domain){
        const auto center=estimate(f,maxIter,x+.5*size,y+.5*size,domain);
        const auto a=estimate(f,maxIter,x+.15*size,y+.15*size,domain);
        const auto b=estimate(f,maxIter,x+.85*size,y+.15*size,domain);
        const auto c=estimate(f,maxIter,x+.15*size,y+.85*size,domain);
        const auto d=estimate(f,maxIter,x+.85*size,y+.85*size,domain);
        const std::array<std::pair<double,bool>,5> tests{{center,a,b,c,d}};
        double lo=1e100,hi=-1e100;bool anyEscape=false,anyUnresolved=false;
        for(const auto& sample:tests){
            if(sample.second){anyEscape=true;lo=std::min(lo,sample.first);hi=std::max(hi,sample.first);}
            else anyUnresolved=true;
        }
        const double variation=anyEscape ? (hi-lo+(anyUnresolved?8.0:0.0)):0.0;
        // Only the cell-center potential chooses the sampling density.
        // Off-center samples guide subdivision, never modify importance weights.
        const double bias=center.second?std::exp2(.5*std::min(center.first,16.0)):1.0;
        const double priority=(variation+(.25*std::log2(bias)))*std::sqrt(size);
        return {x,y,size,center.first,bias,variation,priority,center.second,anyUnresolved};
    }
public:
    using PackedCell=image_seed::PackedCell;
    std::shared_ptr<const image_seed::Atlas> imageAtlas;
    bool fixedDistribution()const{return domain==SampleDomain::Image||domain==SampleDomain::CameraPotential;}
    bool feedbackEnabled()const{return enabled;}
    // Parameter-plane Green function, z starting at c. At this exterior level
    // a few squarings suffice. Stop before overflow; bounded points stay below it.
    static double exteriorPotential(double a,double b){
        double x=a,y=b,scale=1;
        for(unsigned i=0;i<16;++i){
            double norm=x*x+y*y;
            if(norm>1.e20)return .5*scale*std::log(norm);
            double next=x*x-y*y+a;y=2*x*y+b;x=next;scale*=.5;
        }
        return .5*scale*std::log(std::max(1.,x*x+y*y));
    }
    static const std::vector<PackedCell>& contour(){
        static const auto vertices=[]{
            constexpr int sides=512;
            constexpr double level=.65;
            std::vector<PackedCell> v(sides);
            for(int i=0;i<sides;++i){
                const double angle=2*PI*i/sides,x=std::cos(angle),y=std::sin(angle);
                double low=0,high=4;
                for(int k=0;k<42;++k){
                    double r=(low+high)*.5;
                    if(exteriorPotential(-.5+r*x,r*y)<level)low=r;else high=r;
                }
                v[i]={float(low*x),float(low*y),0,0};
            }
            double sum=0;std::array<double,sides> cumulative{};
            for(int i=0;i<sides;++i){
                const auto& a=v[i];const auto& b=v[(i+1)%sides];
                sum+=double(a.x)*b.y-double(a.y)*b.x;cumulative[i]=sum;
            }
            for(int i=0;i<sides;++i)v[i].cdf=float(cumulative[i]/sum);
            return v;
        }();
        return vertices;
    }
    int domainCode()const{return int(domain);}
    void pack(std::vector<PackedCell>& out)const{
        if(domain==SampleDomain::Image){out=*imageAtlas;return;}
        if(domain==SampleDomain::CameraPotential){out=contour();return;}
        out.resize(leaves.size());
        for(size_t i=0;i<leaves.size();++i){
            const auto& c=leaves[i];
            out[i]={float(c.x),float(c.y),float(c.size),float(cdf[i])};
        }
    }
    size_t cells()const{
        if(domain==SampleDomain::Image)return imageAtlas->size();
        return domain==SampleDomain::CameraPotential?contour().size():leaves.size();
    }
    void build(const Frame& f,int maxIter,bool adaptive,SampleDomain selectedDomain){
        domain=selectedDomain;
        if(fixedDistribution()){enabled=false;return;}
        enabled=adaptive;leaves.clear();cdf.clear();prob.clear();baseProb.clear();observed.clear();observedCount.clear();
        if(!enabled){
            leaves.push_back({0,0,1,0,1,0,0,false,false});
        }else{
            // A priority-queue refinement budget concentrates the atlas where
            // equipotential levels change quickly or meet unresolved regions.
            struct Item {Cell cell;int depth;};
            struct Lower {bool operator()(const Item& a,const Item& b)const{
                return a.cell.priority<b.cell.priority;}};
            std::priority_queue<Item,std::vector<Item>,Lower> pending;
            for(int y=0;y<Base;++y)for(int x=0;x<Base;++x){
                pending.push({makeCell(f,maxIter,double(x)/Base,double(y)/Base,1.0/Base,domain),0});
            }
            size_t count=pending.size();
            while(!pending.empty()){
                Item item=pending.top();pending.pop();
                if(item.depth>=MaxLevel || count+3>MaxLeaves || item.cell.variation<.65){
                    leaves.push_back(item.cell);continue;
                }
                count+=3;
                const double half=.5*item.cell.size;
                for(int cy=0;cy<2;++cy)for(int cx=0;cx<2;++cx){
                    pending.push({makeCell(f,maxIter,item.cell.x+cx*half,
                                           item.cell.y+cy*half,half,domain),item.depth+1});
                }
            }
        }
        double weightedArea=0;
        for(const Cell& cell:leaves)weightedArea+=cell.size*cell.size*cell.bias;
        double cumulative=0;
        for(const Cell& cell:leaves){
            const double area=cell.size*cell.size;
            const double p=enabled?area*((1-Alpha)+Alpha*cell.bias/weightedArea):area;
            prob.push_back(p); cumulative+=p;cdf.push_back(cumulative);
        }
        if(!cdf.empty())cdf.back()=1.0;
        baseProb=prob;
        observed.assign(prob.size(),0.0);
        observedCount.assign(prob.size(),0.0);
        std::cout<<"Potential atlas: "<<leaves.size()<<" quadtree cells, "
                 <<(enabled?"potential-weighted":"uniform")<<" sampling, "<<domainName(domain)<<" domain\n";
    }
    void resetImageFeedback(){
        prob=baseProb;
        observed.assign(prob.size(),0.0);
        observedCount.assign(prob.size(),0.0);
        
        rebuildCDF();
    }
    // Retain nearby sampling evidence across a view change and
    // gradually forget it while the camera moves. Epoch changes call build().
    void retargetView(){
        for(size_t j=0;j<observed.size();++j){
            observed[j]*=.94;
            observedCount[j]*=.94;
        }
        // The exploration floor is always present; avoid rebuilding the CDF
        // per mouse event. New accepted seed observations do that in batches.
    }
    void rebuildCDF(){
        cdf.resize(prob.size()); double sum=0;
        for(size_t j=0;j<prob.size();++j){sum+=prob[j];cdf[j]=sum;}
        if(sum>0)for(double& x:cdf)x/=sum;
        if(!cdf.empty())cdf.back()=1.0;
    }
    void observeImage(size_t cell,double interest, unsigned count=1){
        if(!enabled || cell>=prob.size())return;
        observed[cell]+=std::clamp(interest,0.0,1.0)*count;
        observedCount[cell]+=count;
    }
    void finishFeedback(){
        if(!enabled)return;
        // A nonzero exploration floor avoids losing unvisited parameter cells.
        // Screen-space feedback should refine the atlas, not dominate it.
        double sum=0;
        std::vector<double> provisional(prob.size());
        for(size_t j=0;j<prob.size();++j){
            const double prior=0.18;
            const double quality=(observed[j]+prior*6)/(observedCount[j]+6);
            provisional[j]=baseProb[j]*(0.12+6.0*quality);
            sum+=provisional[j];
        }
        for(size_t j=0;j<prob.size();++j){
            prob[j]=0.35*baseProb[j]+0.65*provisional[j]/sum;
            // Recent screen-space feedback matters more than ancient views.
            observed[j]*=0.90;
            observedCount[j]*=0.90;
        }
        rebuildCDF();
    }
    void sample(uint64_t trial,float& u,float& v,float& weight,size_t* cellIndex=nullptr)const{
        const double r=rand01(4*trial);
        if(domain==SampleDomain::Image){
            const auto& cells=*imageAtlas;
            auto it=std::upper_bound(cells.begin(),cells.end(),r,
                [](double value,const PackedCell& cell){return value<cell.cdf;});
            if(cellIndex)*cellIndex=size_t(it-cells.begin());
            u=float(it->x+it->size*rand01(4*trial+1)-.5);
            v=float(it->y+it->size*rand01(4*trial+2)-.5);
            weight=1;return;
        }
        if(domain==SampleDomain::CameraPotential){
            const auto& ring=contour();
            const auto it=std::lower_bound(ring.begin(),ring.end(),r,[](const PackedCell& c,double q){return c.cdf<q;});
            const size_t i=size_t(it-ring.begin());
            const auto& a=ring[i];const auto& b=ring[(i+1)%ring.size()];
            const double radius=std::sqrt(rand01(4*trial+1)),t=rand01(4*trial+2);
            u=float(radius*((1-t)*a.x+t*b.x));v=float(radius*((1-t)*a.y+t*b.y));
            weight=1;if(cellIndex)*cellIndex=i;return;
        }
        const size_t j=std::min<size_t>(leaves.size()-1,
            size_t(std::lower_bound(cdf.begin(),cdf.end(),r)-cdf.begin()));
        if(cellIndex)*cellIndex=j;
        const Cell& cell=leaves[j];
        const double x=cell.x+cell.size*rand01(4*trial+1);
        const double y=cell.y+cell.size*rand01(4*trial+2);
        const auto [sampleU,sampleV]=parameterFromUnitSquare(x,y,domain);
        u=float(sampleU);v=float(sampleV);
        // View-adaptive drawing is intentionally nonuniform.  Do not undo the
        // adaptive proposal by multiplying visits by the inverse probability.
        weight=1.0f;
    }
};

// In local contour coordinates u points down the screen and v points right.
static double cameraOvalScalePerUnitSpan(int width,int height){
    const double halfPixel=.5/std::min(width,height);
    const double halfU=height*halfPixel,halfV=width*halfPixel;
    const auto& ring=PotentialProposal::contour();
    double fit=0;
    for(size_t i=0;i<ring.size();++i){
        const auto& a=ring[i];const auto& b=ring[(i+1)%ring.size()];
        // Each CCW edge bounds the interior by n.p <= n.a. The rectangle's
        // maximum n.p is attained at a corner with the signs of n.
        const double nu=double(b.y)-a.y,nv=double(a.x)-b.x;
        const double edgeDistance=nu*a.x+nv*a.y;
        const double cornerDistance=std::abs(nu)*halfU+std::abs(nv)*halfV;
        fit=std::max(fit,cornerDistance/edgeDistance);
    }
    return 1.2*fit;
}
GridSize::GridSize(int w,int h):
    width(w),height(h),count(checkedCount(w,h)),shortSide(std::min(w,h)),
    cameraOvalScalePerSpan(cameraOvalScalePerUnitSpan(w,h)){}

struct View{double centerU=0,centerV=-0.5,span=3.0;}; // screen X = f1, Y = f2+0.5

struct Reproject {
    GridPtr grid=initialGrid();
    View view;
    std::array<double,dimension-2> hidden{};
    int bank=0,depthMode=1,slabMode=2;
    double sigma=.18,thickness=.5;
    // The slice belongs to the camera, never to the selected navigation bank.
    int normal(int slot)const{return 2+((slot%(dimension-2))+(dimension-2))%(dimension-2);}
    double& depth(int slot){return hidden[normal(slot)-2];}
    double depth(int slot)const{return hidden[normal(slot)-2];}
    double& coordinate(int axis){
        if(axis==0)return view.centerU;
        if(axis==1)return view.centerV;
        return hidden[axis-2];
    }
    // Each pair of banks partitions the 14D screen complement. The vectors
    // travel with the camera; selecting a bank changes controls, not the view.
    std::array<Sedenion,dimension-2> navigation{},singularNavigation{};
    bool navigationReady=false;
    bool twistMode=false;
    double twistAngle=0;
    std::array<double,4> twistDirection{{.7071067811865475244,0,0,.7071067811865475244}};
    std::array<std::array<double,4>,3> twistTangents{{
        {{0,1,0,0}},{{0,0,1,0}},{{.7071067811865475244,0,0,-.7071067811865475244}}
    }};
};
static Sedenion cameraPosition(const Frame& f,const Reproject& r){
    auto point=f.axes[0]*r.view.centerU+f.axes[1]*r.view.centerV;
    for(int i=2;i<dimension;++i)point=point+f.axes[i]*r.hidden[i-2];
    return point;
}
static Frame samplingFrame(Frame f,const Reproject& r,int domain){
    if(domain==int(SampleDomain::CameraPotential)){
        const double scale=r.view.span*r.grid->cameraOvalScalePerSpan;
        f.c0=cameraPosition(f,r);
        // The sharper end of the equipotential is at negative u. SDL rows
        // increase along +f2, so negative u remains screen-up after rotation.
        f.e1=f.axes[1]*scale;f.e2=f.axes[0]*scale;
    }else if(domain==int(SampleDomain::Image)){
        const double perPixel=r.view.span/r.grid->shortSide;
        f.c0=cameraPosition(f,r);
        f.e1=f.axes[0]*(perPixel*r.grid->width);
        f.e2=f.axes[1]*(perPixel*r.grid->height);
    }
    return f;
}
static void focusCamera(const Frame& f,Reproject& r,const Sedenion& point){
    for(int i=0;i<dimension;++i)r.coordinate(i)=dot(point,f.axes[i]);
}
// Compatibility for camera-local depth presets. Interactive flight uses
// travelNavigation(), whose directions are independent of the slice axes.
using NavigationMatrix=std::array<std::array<double,14>,14>;
struct NavigationEigen {
    std::array<double,14> value{};
    NavigationMatrix vector{}; // Columns, sorted from largest eigenvalue.
};
// Small symmetric Jacobi solve. Only the display thread calls this, for two
// 14x14 navigation metrics; it is not part of orbit generation or replay.
static NavigationEigen navigationEigen(NavigationMatrix a,int n){
    NavigationEigen out;
    for(int i=0;i<n;++i)out.vector[i][i]=1;
    double scale=0;
    for(int i=0;i<n;++i)for(int j=0;j<n;++j)scale=std::max(scale,std::abs(a[i][j]));
    const double tolerance=2.e-15*std::max(1.,scale);
    for(int sweep=0;sweep<80;++sweep){
        double off=0;
        for(int p=0;p<n;++p)for(int q=p+1;q<n;++q){
            const double apq=a[p][q];off=std::max(off,std::abs(apq));
            if(std::abs(apq)<=tolerance)continue;
            const double tau=(a[q][q]-a[p][p])/(2*apq);
            const double t=std::copysign(1.,tau)/(std::abs(tau)+std::hypot(1.,tau));
            const double c=1/std::sqrt(1+t*t),s=t*c;
            const double app=a[p][p],aqq=a[q][q];
            a[p][p]=app-t*apq;a[q][q]=aqq+t*apq;a[p][q]=a[q][p]=0;
            for(int k=0;k<n;++k)if(k!=p && k!=q){
                const double akp=a[k][p],akq=a[k][q];
                a[k][p]=a[p][k]=c*akp-s*akq;
                a[k][q]=a[q][k]=s*akp+c*akq;
            }
            for(int k=0;k<n;++k){
                const double vkp=out.vector[k][p],vkq=out.vector[k][q];
                out.vector[k][p]=c*vkp-s*vkq;out.vector[k][q]=s*vkp+c*vkq;
            }
        }
        if(off<=tolerance)break;
    }
    std::array<int,14> order{};
    for(int i=0;i<n;++i)order[i]=i;
    std::stable_sort(order.begin(),order.begin()+n,[&](int a0,int b0){return a[a0][a0]>a[b0][b0];});
    const auto v=out.vector;
    for(int j=0;j<n;++j){
        out.value[j]=a[order[j]][order[j]];
        for(int i=0;i<n;++i)out.vector[i][j]=v[i][order[j]];
    }
    return out;
}
static Sedenion navigationRightProduct(const Sedenion& q,const Sedenion& u){
    Sedenion result{};
    for(int j=0;j<dimension;++j)if(u.v[j]!=0)
        for(int i=0;i<dimension;++i)result.v[i^j]+=cdSign(i,j)*q.v[i]*u.v[j];
    return result;
}
static NavigationMatrix navigationMetric(const std::array<Sedenion,14>& axes,
                                         const Sedenion& u,bool singular){
    NavigationMatrix metric{};
    // This fixed octonion core contains the canonical multiplier support.
    static constexpr int core[]={0,1,2,3,8,9,10,11};
    std::array<Sedenion,14> products{};
    if(singular)for(int i=0;i<14;++i)products[i]=navigationRightProduct(axes[i],u);
    for(int i=0;i<14;++i)for(int j=i;j<14;++j){
        double value=0;
        if(singular)value=-dot(products[i],products[j]); // least stretch first
        else for(int a:core)value+=axes[i].v[a]*axes[j].v[a];
        metric[i][j]=metric[j][i]=value;
    }
    return metric;
}
// Choose the preferred 7D subspace. At a repeated cutoff eigenvalue, use the
// part of its eigenspace closest to the existing first bank. In particular a
// scalar multiple of the identity cannot spontaneously rotate a bank.
static NavigationMatrix navigationTarget(const NavigationMatrix& metric){
    const auto eig=navigationEigen(metric,14);
    const double cutoff=.5*(eig.value[6]+eig.value[7]);
    double magnitude=1;
    for(double x:eig.value)magnitude=std::max(magnitude,std::abs(x));
    const double clusterTolerance=1.e-9*magnitude;
    NavigationMatrix target{};
    int chosen=0,cluster=0;
    std::array<int,14> clustered{};
    for(int j=0;j<14;++j){
        if(eig.value[j]>cutoff+clusterTolerance){
            for(int i=0;i<14;++i)target[i][chosen]=eig.vector[i][j];
            ++chosen;
        }else if(eig.value[j]>=cutoff-clusterTolerance)clustered[cluster++]=j;
    }
    if(chosen>7 || chosen+cluster<7)throw std::runtime_error("Invalid navigation eigenspace split");
    if(chosen<7){
        NavigationMatrix overlap{};
        for(int i=0;i<cluster;++i)for(int j=i;j<cluster;++j){
            double x=0;
            for(int k=0;k<7;++k)x+=eig.vector[k][clustered[i]]*eig.vector[k][clustered[j]];
            overlap[i][j]=overlap[j][i]=x;
        }
        const auto near=navigationEigen(overlap,cluster);
        const int needed=7-chosen;
        for(int j=0;j<needed;++j)for(int i=0;i<14;++i)
            for(int k=0;k<cluster;++k)
                target[i][chosen+j]+=eig.vector[i][clustered[k]]*near.vector[k][j];
    }
    return target;
}
// Parallel-transport the complete hidden frame along the shortest rotations
// between its current and preferred first-bank subspaces. Eigenvectors are
// used only to identify a subspace; they never replace the visible controls.
static bool alignNavigation(std::array<Sedenion,14>& axes,const Sedenion& u,
                            bool singular,double maxAngle){
    if(!(maxAngle>0))return false;
    const auto target=navigationTarget(navigationMetric(axes,u,singular));
    NavigationMatrix overlapGram{};
    for(int i=0;i<7;++i)for(int j=i;j<7;++j){
        double value=0;
        for(int k=0;k<7;++k)value+=target[k][i]*target[k][j];
        overlapGram[i][j]=overlapGram[j][i]=value;
    }
    const auto principal=navigationEigen(overlapGram,7);
    NavigationMatrix along{},toward{};
    std::array<double,7> cosine{};
    for(int j=0;j<7;++j){
        for(int i=0;i<14;++i)for(int k=0;k<7;++k)
            toward[i][j]+=target[i][k]*principal.vector[k][j];
        double length2=0;
        for(int i=0;i<7;++i)length2+=toward[i][j]*toward[i][j];
        cosine[j]=std::sqrt(std::max(0.,length2));
        if(cosine[j]>1.e-10){
            for(int i=0;i<7;++i)along[i][j]=toward[i][j]/cosine[j];
        }else{
            // The subspaces may be exactly orthogonal. Complete the source
            // principal directions deterministically within the current bank.
            bool found=false;
            for(int seed=0;seed<7 && !found;++seed){
                std::array<double,7> x{};x[seed]=1;
                for(int pass=0;pass<2;++pass)for(int k=0;k<j;++k){
                    double p=0;for(int i=0;i<7;++i)p+=x[i]*along[i][k];
                    for(int i=0;i<7;++i)x[i]-=p*along[i][k];
                }
                double norm=0;for(double z:x)norm+=z*z;
                if(norm>1.e-12){
                    norm=std::sqrt(norm);
                    for(int i=0;i<7;++i)along[i][j]=x[i]/norm;
                    found=true;
                }
            }
            if(!found)throw std::runtime_error("Could not complete navigation principal frame");
        }
    }
    const auto before=axes;
    bool changed=false;
    for(int j=0;j<7;++j){
        double sine2=0;
        for(int i=7;i<14;++i)sine2+=toward[i][j]*toward[i][j];
        const double sine=std::sqrt(std::max(0.,sine2));
        if(sine<1.e-10)continue;
        const double angle=std::min(maxAngle,std::atan2(sine,cosine[j]));
        if(angle<1.e-10)continue;
        Sedenion a{},b{};
        for(int i=0;i<7;++i)a=a+before[i]*along[i][j];
        for(int i=7;i<14;++i)b=b+before[i]*(toward[i][j]/sine);
        const double c=std::cos(angle),s=std::sin(angle);
        for(int i=0;i<14;++i){
            const double av=along[i][j],bv=i<7?0:toward[i][j]/sine;
            axes[i]=axes[i]+a*((c-1)*av-s*bv)+b*(s*av+(c-1)*bv);
        }
        changed=true;
    }
    return changed;
}
static void rebuildNavigation(const Frame& f,Reproject& r,const Sedenion& u){
    for(int i=0;i<14;++i)r.navigation[i]=r.singularNavigation[i]=f.axes[i+2];
    alignNavigation(r.navigation,u,false,PI*.5);
    alignNavigation(r.singularNavigation,u,true,PI*.5);
    r.navigationReady=true;
}
// Alignment affects controls only, so it never invalidates a histogram. Pause
// it for an entire held gesture, including keyboard flight, for a stable grip.
static bool advanceNavigationAlignment(const Frame& f,Reproject& r,const Sedenion& u,
                                       double dt,bool gestureHeld){
    if(gestureHeld)return false;
    if(!r.navigationReady){rebuildNavigation(f,r,u);return true;}
    const double step=std::min(.035,.8*std::max(0.,dt));
    const bool a=alignNavigation(r.navigation,u,false,step);
    const bool b=alignNavigation(r.singularNavigation,u,true,step);
    return a||b;
}
static const char* navigationBankName(int bank){
    static constexpr const char* names[]={"Core","Transverse","Compression","Expansion"};
    return names[((bank%4)+4)%4];
}
static int modifierSlot(unsigned mod){
    return ((mod & KMOD_CTRL)?1:0)+((mod & KMOD_ALT)?2:0);
}
static std::string navigationSlotLabel(const Reproject& r,unsigned mod){
    static constexpr const char* labels[]={"1 / 2","3 / 4","5 / 6","7 / -"};
    return std::string(navigationBankName(r.bank))+" "+labels[modifierSlot(mod)];
}
static const Sedenion& navigationDirection(const Reproject& r,int local){
    const int bank=((r.bank%4)+4)%4;
    return (bank<2?r.navigation:r.singularNavigation)[7*(bank%2)+local];
}
static void ensureNavigation(const Frame& f,Reproject& r){
    // Normal startup/preset/restore calls rebuildNavigation with the real u.
    // This fallback keeps geometry usable by old camera-only callers.
    if(!r.navigationReady)rebuildNavigation(f,r,basisUnit(0));
}
// Apply one ambient orthogonal transform to both the camera and the control
// frames. Coordinates receive its inverse, so the world-space center is fixed.
static void rotateNavigationPlane(Frame& f,Reproject& r,const Sedenion& a,
                                  const Sedenion& b,double angle){
    if(angle==0)return;
    const double c=std::cos(angle),s=std::sin(angle);
    const auto center=cameraPosition(f,r);
    const double ca=dot(center,a),cb=dot(center,b);
    auto rotate=[&](const Sedenion& q){
        const double qa=dot(q,a),qb=dot(q,b);
        return q+a*((c-1)*qa-s*qb)+b*(s*qa+(c-1)*qb);
    };
    for(int i=0;i<dimension;++i){
        const auto old=f.axes[i];
        r.coordinate(i)+=((c-1)*ca+s*cb)*dot(old,a)+((c-1)*cb-s*ca)*dot(old,b);
        f.axes[i]=rotate(old);
    }
    if(r.navigationReady){
        for(auto& q:r.navigation)q=rotate(q);
        for(auto& q:r.singularNavigation)q=rotate(q);
    }
}
static void rotateCamera(Frame& f,Reproject& r,int a,int b,double angle){
    const auto x=f.axes[a],y=f.axes[b];
    rotateNavigationPlane(f,r,x,y,angle);
}
static bool travelNavigation(Frame& f,Reproject& r,double first,double second,unsigned mod){
    if(first==0 && second==0)return false;
    ensureNavigation(f,r);
    const int local=2*modifierSlot(mod);
    auto movement=navigationDirection(r,local)*first;
    if(local+1<7)movement=movement+navigationDirection(r,local+1)*second;
    if(dot(movement,movement)==0)return false;
    // Add components rather than reprojecting the entire existing center.
    for(int i=0;i<dimension;++i)r.coordinate(i)+=dot(movement,f.axes[i]);
    return true;
}
static constexpr unsigned fineDivisor=50;
static double inputGain(unsigned mod){return (mod & KMOD_SHIFT)?1./fineDivisor:1.;}

// Pointer coordinates are centered on the drawable and use its short side as
// the unit on both axes. Thus a circular drag stays circular on a wide screen.
struct ScreenPoint{double x,y;};
static constexpr double rollCenterRadius=.04;
static double grabAngle(ScreenPoint from,ScreenPoint to,bool centerScrub){
    const double dx=to.x-from.x,dy=to.y-from.y;
    if(centerScrub)return dx*PI;
    // The polar angle is undefined at the pivot. Skip a segment crossing the
    // center rather than turning by half a revolution in a single mouse event.
    const double distance2=dx*dx+dy*dy;
    if(distance2==0)return 0;
    const double t=std::clamp(-(from.x*dx+from.y*dy)/distance2,0.,1.);
    if(std::hypot(from.x+t*dx,from.y+t*dy)<rollCenterRadius)return 0;
    return std::atan2(from.x*to.y-from.y*to.x,from.x*to.x+from.y*to.y);
}
static bool dragCamera(Frame& f,Reproject& r,int button,unsigned mod,ScreenPoint from,
                       ScreenPoint to,bool centerScrub){
    const double dx=to.x-from.x,dy=to.y-from.y;
    if(dx==0 && dy==0)return false;
    const double gain=inputGain(mod);
    const int slot=modifierSlot(mod),local=2*slot;
    if(button==SDL_BUTTON_LEFT && slot==1){
        // Keep the original Ctrl-left screen-roll alias in both modes.
        const double angle=-gain*grabAngle(from,to,centerScrub);
        if(angle==0)return false;
        rotateCamera(f,r,0,1,angle);
    }else if(button==SDL_BUTTON_LEFT){
        r.view.centerU-=dx*r.view.span*gain;r.view.centerV-=dy*r.view.span*gain;
    }else if(button==SDL_BUTTON_RIGHT){
        ensureNavigation(f,r);
        bool changed=false;
        if(dx!=0){
            const auto screen=f.axes[0],hidden=navigationDirection(r,local);
            rotateNavigationPlane(f,r,screen,hidden,PI*dx*gain);changed=true;
        }
        if(dy!=0 && local+1<7){
            const auto screen=f.axes[1],hidden=navigationDirection(r,local+1);
            rotateNavigationPlane(f,r,screen,hidden,PI*dy*gain);changed=true;
        }
        return changed;
    }else if(button==SDL_BUTTON_MIDDLE){
        const double angle=-gain*grabAngle(from,to,centerScrub);
        if(angle==0)return false;
        if(slot==0)rotateCamera(f,r,0,1,angle);
        else{
            if(local+1>=7)return false;
            ensureNavigation(f,r);
            const auto a=navigationDirection(r,local),b=navigationDirection(r,local+1);
            rotateNavigationPlane(f,r,a,b,angle);
        }
    }else return false;
    return true;
}
static bool wheelCamera(Frame& f,Reproject& r,unsigned mod,ScreenPoint cursor,double ticks){
    if(ticks==0)return false;
    const double step=.25*ticks*inputGain(mod);
    if(modifierSlot(mod)==0){
        const double before=r.view.span;
        r.view.span=std::clamp(before*std::pow(.80,step),1.e-7,48.);
        if(before==r.view.span)return false;
        r.view.centerU+=cursor.x*(before-r.view.span);
        r.view.centerV+=cursor.y*(before-r.view.span);
    }else return travelNavigation(f,r,step*.08*r.view.span,0,mod);
    return true;
}

// Canonical unit multipliers have four continuous DOF. The sign equivalence
// (u,v)->(-u,-v) permits theta in [0,pi/2]; v is always conj(u).
static Sedenion twistMultiplier(const Reproject& r){
    static constexpr int support[]={1,8,9,10};
    Sedenion u{};
    const double theta=std::clamp(r.twistAngle,0.,PI*.5);
    const double s=theta==0?0:std::sin(theta);
    u.v[0]=theta==PI*.5?0:std::cos(theta);
    for(int i=0;i<4;++i)u.v[support[i]]=s*r.twistDirection[i];
    return u;
}
static void syncTwistFromMultiplier(Reproject& r,const Sedenion& u){
    static constexpr int support[]={1,8,9,10};
    double norm2=0;
    for(int i=0;i<dimension;++i){
        bool allowed=i==0;
        for(int index:support)allowed=allowed||i==index;
        if(!allowed && u.v[i]!=0)throw std::runtime_error("Twist multiplier is outside canonical support");
        norm2+=u.v[i]*u.v[i];
    }
    if(!(norm2>0) || !std::isfinite(norm2))throw std::runtime_error("Invalid twist multiplier");
    const double sign=u.v[0]<0?-1.:1.;
    double imag2=0;for(int i:support)imag2+=u.v[i]*u.v[i];
    const double imag=std::sqrt(imag2);
    r.twistAngle=std::atan2(imag,std::abs(u.v[0]));
    if(imag>0)for(int i=0;i<4;++i)r.twistDirection[i]=sign*u.v[support[i]]/imag;
    // Preserve old tangent directions as far as possible on explicit restore.
    const auto old=r.twistTangents;
    for(int j=0;j<3;++j){
        bool found=false;
        for(int seed=-1;seed<4 && !found;++seed){
            std::array<double,4> x{};
            if(seed<0)x=old[j];else x[seed]=1;
            for(int pass=0;pass<2;++pass){
                double p=0;for(int i=0;i<4;++i)p+=x[i]*r.twistDirection[i];
                for(int i=0;i<4;++i)x[i]-=p*r.twistDirection[i];
                for(int k=0;k<j;++k){
                    p=0;for(int i=0;i<4;++i)p+=x[i]*r.twistTangents[k][i];
                    for(int i=0;i<4;++i)x[i]-=p*r.twistTangents[k][i];
                }
            }
            double n=0;for(double z:x)n+=z*z;
            if(n>1.e-20){
                n=std::sqrt(n);for(int i=0;i<4;++i)r.twistTangents[j][i]=x[i]/n;
                found=true;
            }
        }
        if(!found)throw std::runtime_error("Could not complete twist tangent frame");
    }
}
static void rotateTwistDirection(Reproject& r,int tangent,double angle){
    if(angle==0)return;
    const auto before=r.twistDirection,along=r.twistTangents[tangent];
    const double c=std::cos(angle),s=std::sin(angle);
    for(int i=0;i<4;++i){
        r.twistDirection[i]=c*before[i]+s*along[i];
        r.twistTangents[tangent][i]=c*along[i]-s*before[i];
    }
}
// Combine XY into one tangent-plane rotation. Splitting a straight drag into
// more mouse events must not change its endpoint, and reversing that drag must
// restore the complete control frame. Sequential X-then-Y rotations lack both
// properties because the two rotations do not commute.
static void steerTwistDirection(Reproject& r,int first,int second,double a,double b){
    const double angle=std::hypot(a,b);
    if(angle==0)return;
    const double wa=a/angle,wb=b/angle,c=std::cos(angle),s=std::sin(angle);
    const auto before=r.twistDirection;
    std::array<double,4> along{},correction{};
    for(int i=0;i<4;++i){
        along[i]=wa*r.twistTangents[first][i]+wb*r.twistTangents[second][i];
        correction[i]=(c-1)*along[i]-s*before[i];
        r.twistDirection[i]=c*before[i]+s*along[i];
    }
    for(int i=0;i<4;++i){
        r.twistTangents[first][i]+=wa*correction[i];
        r.twistTangents[second][i]+=wb*correction[i];
    }
}
// Left drag retains camera pan/Ctrl-roll; the caller routes it to dragCamera.
// A true return also records orientation edits made at theta=0, when u itself
// remains the identity but the next strength increase must retain that edit.
static bool dragTwist(Sedenion& u,Reproject& r,int button,unsigned mod,ScreenPoint from,
                      ScreenPoint to,bool /*centerScrub*/){
    const double dx=to.x-from.x,dy=to.y-from.y,gain=inputGain(mod);
    const int tangent=modifierSlot(mod)%3;
    if(button==SDL_BUTTON_RIGHT){
        if(dx==0 && dy==0)return false;
        steerTwistDirection(r,tangent,(tangent+1)%3,PI*dx*gain,PI*dy*gain);
    }else if(button==SDL_BUTTON_MIDDLE){
        // The third direction is a horizontal scrub, independent of where the
        // gesture starts. Screen-centered polar roll remains a View control.
        const double angle=-PI*dx*gain;
        if(angle==0)return false;
        rotateTwistDirection(r,(tangent+2)%3,angle);
    }else return false;
    u=twistMultiplier(r);
    return true;
}
static bool wheelTwist(Sedenion& u,Reproject& r,unsigned mod,double ticks){
    const double before=r.twistAngle;
    r.twistAngle=std::clamp(before+.035*ticks*inputGain(mod),0.,PI*.5);
    if(before==r.twistAngle)return false;
    u=twistMultiplier(r);
    return true;
}

static void navigationSelfTest(){
    auto require=[](bool condition,const char* what){
        if(!condition)throw std::runtime_error(std::string("Navigation self-test: ")+what);
    };
    auto error=[](const Sedenion& a,const Sedenion& b){const auto d=a-b;return std::sqrt(dot(d,d));};
    auto frameError=[](const Frame& f,const Reproject& r){
        double worst=0;
        for(int i=0;i<16;++i)for(int j=0;j<16;++j)
            worst=std::max(worst,std::abs(dot(f.axes[i],f.axes[j])-(i==j?1.:0.)));
        for(const auto* axes:{&r.navigation,&r.singularNavigation}){
            for(int i=0;i<14;++i){
                for(int screen=0;screen<2;++screen)worst=std::max(worst,std::abs(dot((*axes)[i],f.axes[screen])));
                for(int j=0;j<14;++j)worst=std::max(worst,std::abs(dot((*axes)[i],(*axes)[j])-(i==j?1.:0.)));
            }
        }
        return worst;
    };
    Frame f{};for(int i=0;i<16;++i)f.axes[i]=basisUnit(i);
    Reproject r;
    r.view.centerU=.7;r.view.centerV=-.4;
    for(int i=0;i<14;++i)r.hidden[i]=.04*(i-5);
    auto u=basisUnit(0);
    rebuildNavigation(f,r,u);
    require(frameError(f,r)<1.e-11,"initial hidden basis rank/orthonormality");
    const auto savedAxes=f.axes;
    const auto center=cameraPosition(f,r);
    const auto depth0=r.depth(0),depth1=r.depth(1);
    const unsigned mods[]={0,unsigned(KMOD_CTRL),unsigned(KMOD_ALT),unsigned(KMOD_CTRL|KMOD_ALT)};
    std::array<Sedenion,14> reachable{};int count=0;
    for(int bank=0;bank<2;++bank){
        r.bank=bank;
        for(unsigned mod:mods){
            const int local=2*modifierSlot(mod);
            reachable[count++]=navigationDirection(r,local);
            auto moved=r;
            travelNavigation(f,moved,.17,local+1<7?-.09:0,mod);
            auto expected=center+navigationDirection(r,local)*.17;
            if(local+1<7){
                reachable[count++]=navigationDirection(r,local+1);
                expected=expected-navigationDirection(r,local+1)*.09;
            }
            require(error(cameraPosition(f,moved),expected)<1.e-12,"selected-bank translation");
        }
    }
    require(count==14,"all fourteen navigation directions reachable");
    for(int i=0;i<14;++i)for(int j=0;j<14;++j)
        require(std::abs(dot(reachable[i],reachable[j])-(i==j?1.:0.))<1.e-11,"Core/Transverse complement rank fourteen");
    for(int bank=0;bank<4;++bank){
        r.bank=bank;
        require(r.normal(0)==2 && r.normal(1)==3 && r.depth(0)==depth0 && r.depth(1)==depth1,"bank changed rendered slice");
        require(error(cameraPosition(f,r),center)==0,"bank changed camera position");
        for(int i=0;i<16;++i)require(error(f.axes[i],savedAxes[i])==0,"bank changed projection axes");
    }
    {
        auto aliasFrame=f,middleFrame=f;auto aliasCamera=r,middleCamera=r;
        const ScreenPoint from{.3,.2},to{.2,.3};
        require(dragCamera(aliasFrame,aliasCamera,SDL_BUTTON_LEFT,KMOD_CTRL,from,to,false),"Ctrl-left roll did not act");
        dragCamera(middleFrame,middleCamera,SDL_BUTTON_MIDDLE,0,from,to,false);
        for(int i=0;i<16;++i)require(error(aliasFrame.axes[i],middleFrame.axes[i])==0,"Ctrl-left roll alias differs from middle roll");
        require(error(cameraPosition(aliasFrame,aliasCamera),center)<1.e-12,"Ctrl-left roll moved camera center");
    }
    // Mixed hidden and screen rotations test full-frame transport, not just
    // independent Givens pairs in the original coordinate basis.
    for(int step=0;step<2000;++step){
        r.bank=step%4;const unsigned mod=mods[(step/4)%4];
        const ScreenPoint from{.2,.3},to{.2+.012*(rand01(3*step)-.5),.3+.012*(rand01(3*step+1)-.5)};
        dragCamera(f,r,SDL_BUTTON_RIGHT,mod,from,to,false);
        if(step%9==0)rotateCamera(f,r,0,1,.013*(rand01(3*step+2)-.5));
    }
    const double orthogonalError=frameError(f,r),centerError=error(cameraPosition(f,r),center);
    require(orthogonalError<2.e-10,"transported camera/navigation orthonormality");
    require(centerError<2.e-9,"camera rotation changed world center");
    const auto held=r.navigation;
    require(!advanceNavigationAlignment(f,r,u,.016,true),"alignment ran during gesture");
    for(int i=0;i<14;++i)require(error(r.navigation[i],held[i])==0,"held navigation frame changed");
    const auto identitySingular=r.singularNavigation;
    for(int i=0;i<40;++i)advanceNavigationAlignment(f,r,u,.016,false);
    for(int i=0;i<14;++i)require(error(r.singularNavigation[i],identitySingular[i])<1.e-9,"identity singular degeneracy changed bank");
    require(frameError(f,r)<2.e-9,"idle alignment lost frame rank");
    // A maximally reversed bank must realign even at a 90-degree principal
    // angle, where gradient-only alignment would incorrectly stand still.
    for(int i=0;i<16;++i)f.axes[i]=basisUnit(i);
    rebuildNavigation(f,r,u);
    for(int i=0;i<7;++i)std::swap(r.navigation[i],r.navigation[i+7]);
    for(int i=0;i<70;++i)advanceNavigationAlignment(f,r,u,.05,false);
    const auto coreMetric=navigationMetric(r.navigation,u,false);
    double coreScore=0;for(int i=0;i<7;++i)coreScore+=coreMetric[i][i];
    require(coreScore>5.999999,"orthogonal bank did not realign to core");
    // Compression uses the actual right-product Gram matrix, including its
    // nullspace. For this zero divisor the full Gram matrix has zero modes.
    u=(basisUnit(1)+basisUnit(10))*(1/std::sqrt(2.));
    rebuildNavigation(f,r,u);
    const auto singular=navigationEigen(navigationMetric(r.singularNavigation,u,true),14);
    require(singular.value[0]>-1.e-10 && singular.value[13]<-1.9,"zero-divisor singular structure");
    const auto stretch=navigationMetric(r.singularNavigation,u,true);
    double compression=0,expansion=0;
    for(int i=0;i<7;++i){compression-=stretch[i][i];expansion-=stretch[i+7][i+7];}
    require(compression<3.00000001 && expansion>10.99999999,"compression/expansion subspace ordering");
    require(frameError(f,r)<2.e-9,"zero-divisor frame orthonormality");
    // Finite differences of the three orientation motions and strength motion
    // must span the complete four-dimensional tangent space of unit u.
    Reproject twist;twist.twistAngle=.6;
    const auto base=twistMultiplier(twist);
    std::array<Sedenion,4> derivatives{};
    const double h=1.e-5;
    for(int k=0;k<4;++k){
        auto t=twist;auto changed=base;
        if(k==0)dragTwist(changed,t,SDL_BUTTON_RIGHT,0,{0,0},{h,0},true);
        if(k==1)dragTwist(changed,t,SDL_BUTTON_RIGHT,0,{0,0},{0,h},true);
        if(k==2)dragTwist(changed,t,SDL_BUTTON_MIDDLE,0,{0,0},{h,0},true);
        if(k==3)wheelTwist(changed,t,0,h);
        require(std::abs(dot(changed,changed)-1)<1.e-12,"twist left unit sphere");
        auto direction=(changed-base)*(1/h);
        for(int j=0;j<k;++j)direction=direction-derivatives[j]*dot(direction,derivatives[j]);
        require(dot(direction,direction)>1.e-4,"twist controls lost a degree of freedom");
        derivatives[k]=unit(direction);
    }
    auto twistFrameError=[](const Reproject& a,const Reproject& b){
        double error=0;
        for(int i=0;i<4;++i){
            error=std::max(error,std::abs(a.twistDirection[i]-b.twistDirection[i]));
            for(int k=0;k<3;++k)error=std::max(error,std::abs(a.twistTangents[k][i]-b.twistTangents[k][i]));
        }
        return error;
    };
    const unsigned twistModifiers[]={0,unsigned(KMOD_CTRL),unsigned(KMOD_ALT),unsigned(KMOD_CTRL|KMOD_ALT),unsigned(KMOD_SHIFT)};
    for(unsigned modifiers:twistModifiers){
        auto direct=twist,segmented=twist;auto directU=base,segmentedU=base;
        dragTwist(directU,direct,SDL_BUTTON_RIGHT,modifiers,{0,0},{.2,-.3},false);
        for(int i=0;i<128;++i)
            dragTwist(segmentedU,segmented,SDL_BUTTON_RIGHT,modifiers,{0,0},{.2/128,-.3/128},false);
        require(twistFrameError(direct,segmented)<1.e-12,"twist depends on mouse event subdivision");
        dragTwist(directU,direct,SDL_BUTTON_RIGHT,modifiers,{.2,-.3},{0,0},false);
        require(twistFrameError(direct,twist)<1.e-12,"reverse twist drag did not restore its frame");
        auto center=twist,offset=twist;auto centerU=base,offsetU=base;
        dragTwist(centerU,center,SDL_BUTTON_MIDDLE,modifiers,{0,0},{.15,0},true);
        dragTwist(offsetU,offset,SDL_BUTTON_MIDDLE,modifiers,{.6,-.4},{.75,.3},false);
        require(twistFrameError(center,offset)<1.e-12,"third twist turn depends on pointer position");
    }
    std::cout<<"Navigation self-test passed: 14 hidden directions, fixed slice banks, transported frame, zero-divisor metric, 4 twist DOF, reversible steering"
             <<"; max orthogonality error="<<orthogonalError<<" center error="<<centerError<<"\n";
}
// Fixed-point visit basis: 1, 1/n, scalar, scalar/n, scalar^2.
// Square dynamics use their stored escape potential. Twisted dynamics use
// the visit age n, a finite observation that also describes returning orbits.
// Scalar units are 1/16; all five planes have the same 4096-unit density scale
// (the scalar planes additionally carry POT_SCALE).
static constexpr uint64_t POT_SCALE=16;
static uint32_t potentialCode(float lambda){
    return uint32_t(std::clamp(std::llround(POT_SCALE*std::max(0.0f,lambda)),0ll,65535ll));
}
// Encode the potential once per orbit. Age needs only the existing loop index;
// its 4095 15/16-step cap preserves the established histogram arithmetic range.
// CUDA passes its compile-time kernel choice, eliminating the policy branch.
static BRUHT_DYN uint32_t orbitColorCode(uint32_t encodedPotential,uint32_t iteration,bool square){
    return square?encodedPotential:(iteration<4096u?iteration*16u:65535u);
}
struct VisitContrib {
    uint32_t pixel=0;
    std::array<uint64_t,5> channel{};
};
// Projection and rounding depend only on the orbit, step and camera.
static bool evaluateVisit(Sedenion q,const Frame& f,const Reproject& rp,
                          uint32_t iteration,float seedWeight,uint32_t potential,
                          uint64_t jitter,VisitContrib& result){
    const double u=dot(q,f.axes[0]),v=dot(q,f.axes[1]);
    const int W=rp.grid->width,H=rp.grid->height;
    const double scale=rp.grid->shortSide/rp.view.span;
    const double px=(u-rp.view.centerU)*scale+W*.5;
    const double py=(v-rp.view.centerV)*scale+H*.5;
    if(!(px>=0 && px<W && py>=0 && py<H))return false;
    const int x=int(px),y=int(py);
    const double z=dot(q,f.axes[rp.normal(0)])-rp.depth(0);
    double depthWeight=1.0;
    if(rp.depthMode==0){if(std::abs(z)>rp.sigma)return false;}
    else if(rp.depthMode==1){
        if(std::abs(z)>rp.sigma*3.0)return false;
        depthWeight=std::exp(-.5*z*z/(rp.sigma*rp.sigma));
    }
    if(rp.slabMode){
        const double w=dot(q,f.axes[rp.normal(1)])-rp.depth(1);
        if(rp.slabMode==1){if(std::abs(w)>rp.thickness)return false;}
        else{
            if(std::abs(w)>3*rp.thickness)return false;
            depthWeight*=std::exp(-.5*w*w/(rp.thickness*rp.thickness));
        }
    }
    const double exact=4096.0*depthWeight*seedWeight;
    const uint64_t key=jitter ^ (uint64_t(uint32_t(x))<<32) ^ uint32_t(y);
    uint64_t count=uint64_t(std::floor(exact));
    if(rand01(key)<exact-double(count))++count;
    if(!count)return false;
    const double timeExact=double(count)/double(iteration);
    uint64_t inverse=uint64_t(std::floor(timeExact));
    if(rand01(key ^ UINT64_C(0x4d3c2b1a99ef0071))<timeExact-double(inverse))++inverse;
    result.pixel=uint32_t(y*W+x);
    result.channel={count,inverse,count*uint64_t(potential),
                    inverse*uint64_t(potential),
                    count*uint64_t(potential)*potential/POT_SCALE};
    return true;
}
static void addVisit(std::vector<uint64_t>& hist,Sedenion q,const Frame& f,const Reproject& rp,
                     uint32_t iteration,float seedWeight,uint32_t potential,uint64_t jitter){
    VisitContrib visit;
    if(!evaluateVisit(q,f,rp,iteration,seedWeight,potential,jitter,visit))return;
    for(size_t k=0;k<5;++k)hist[k*rp.grid->count+visit.pixel]+=visit.channel[k];
}

static bool inView(Sedenion q,const Frame& f,const Reproject& r){
    double x=(dot(q,f.axes[0])-r.view.centerU)/r.view.span*r.grid->shortSide/r.grid->width+.5;
    double y=(dot(q,f.axes[1])-r.view.centerV)/r.view.span*r.grid->shortSide/r.grid->height+.5;
    return x>=0 && x<1 && y>=0 && y<1 &&
        (r.depthMode==2 || std::abs(dot(q,f.axes[r.normal(0)])-r.depth(0))<=r.sigma*(r.depthMode==1?3:1)) &&
        (r.slabMode==0 || std::abs(dot(q,f.axes[r.normal(1)])-r.depth(1))<=r.thickness*(r.slabMode==2?3:1));
}

static unsigned hostWorkers(){return std::clamp(std::thread::hardware_concurrency(),1u,8u);}
template<class F> static void parallelRanges(unsigned n,unsigned workers,F run){
    if(workers<=1){run(0,0,n);return;}
    std::vector<std::thread> threads;
    std::vector<std::exception_ptr> errors(workers);
    auto task=[&](unsigned i){
        try{run(i,uint64_t(n)*i/workers,uint64_t(n)*(i+1)/workers);}
        catch(...){errors[i]=std::current_exception();}
    };
    try{for(unsigned i=1;i<workers;++i)threads.emplace_back(task,i);}
    catch(...){for(auto& t:threads)t.join();throw;}
    task(0);
    for(auto& t:threads)t.join();
    for(auto& e:errors)if(e)std::rethrow_exception(e);
}
// Append measures so existing bookmarks keep the original five meanings.
static constexpr const char* measureNames[]={
    "VISITS","EARLY","LATE","POTENTIAL MASS","SPREAD MASS",
    "COHERENT MASS","POTENTIAL ENERGY","LOW POTENTIAL MASS","MEAN POTENTIAL",
    "POTENTIAL RMS","POTENTIAL DEVIATION","EARLY FRACTION"
};
static constexpr const char* axisNames[]={"DENSITY","ESCAPE POTENTIAL","INVERSE TIME","POTENTIAL SPREAD","EARLY BIAS"};
static const char* measureName(int index,const DynamicsPlan& plan){
    static constexpr const char* ageNames[]={
        "VISITS","EARLY","LATE","AGE MASS","AGE SPREAD MASS",
        "COHERENT MASS","AGE ENERGY","YOUNG AGE MASS","MEAN AGE",
        "AGE RMS","AGE DEVIATION","EARLY FRACTION"
    };
    static_assert(std::size(ageNames)==std::size(measureNames),"Color measures must keep their stored indices");
    return plan.kernel==DynamicsKernel::Square?measureNames[index]:ageNames[index];
}
static const char* colorAxisName(int index,const DynamicsPlan& plan){
    static constexpr const char* ageNames[]={"DENSITY","ORBIT AGE","INVERSE TIME","AGE SPREAD","EARLY AGE BIAS"};
    static_assert(std::size(ageNames)==std::size(axisNames),"Color axes must keep their stored indices");
    return plan.kernel==DynamicsKernel::Square?axisNames[index]:ageNames[index];
}
struct Palette{const char* name;uint32_t stops[5];};
static constexpr Palette palettes[]={
    {"SILVER",  {0xa7a7a7,0xbdbdbd,0xd5d5d5,0xebebeb,0xffffff}},
    {"AURORA",  {0x51ff9d,0x4de6cb,0x759de9,0xbb89ef,0xffdeff}},
    {"EMBER",   {0x713f94,0xc44a72,0xf37a48,0xffbd59,0xfff0be}},
    {"ABYSS",   {0x4c3896,0x3c65c2,0x249da6,0x88d59e,0xf0f3c4}},
    {"ICE FIRE",{0x4885dc,0x8dc5ef,0xf3eee3,0xf2a36d,0xd44b53}},
    {"SPECTRUM",{0x9564ec,0x4aa7ef,0x5fe4b5,0xf3cf60,0xe45e75}}
};
struct DrawParams{
    double exposure=1;
    int hue=0,contrast=128,time=0;
    double contrastValue()const{return contrast<=128?contrast/128.:1.+(contrast-128)/127.;}
    void stepKnob(int selected,int delta){
        if(selected==0)hue=(hue+delta+256)%256;
        else if(selected==1)contrast=std::clamp(contrast+delta,0,255);
        else time=std::clamp(time+delta,0,255);
    }
    int measure=0,palette=1,axis=1,mode=1;
    bool gate=false,classicTone=false;
    // Generated recipes are resolved once per command and stored in full.
    // Preset indices remain available when plain T/Y/U resumes cycling.
    bool customMeasure=false,customPalette=false,customAxis=false;
    std::array<double,4> measureParams{{1.,0.,0.,0.}};
    std::array<double,8> paletteParams{{.60,.30,.85,.35,.32,.90,1.,0.}};
    std::array<double,5> axisWeights{{1.,0.,0.,0.,0.}};
};
static const char* measureName(const DrawParams& d,const DynamicsPlan& plan){
    return d.customMeasure?"CUSTOM MEASURE":measureName(d.measure,plan);
}
static const char* colorAxisName(const DrawParams& d,const DynamicsPlan& plan){
    return d.customAxis?"CUSTOM AXIS":colorAxisName(d.axis,plan);
}
static const char* paletteName(const DrawParams& d){return d.customPalette?"GENERATED":palettes[d.palette].name;}
static bool sameColorMeasure(const DrawParams& a,const DrawParams& b){
    return a.customMeasure==b.customMeasure &&
        (a.customMeasure?a.measureParams==b.measureParams:a.measure==b.measure);
}
static bool sameColorAxis(const DrawParams& a,const DrawParams& b){
    return a.customAxis==b.customAxis && (a.customAxis?a.axisWeights==b.axisWeights:a.axis==b.axis);
}
static bool sameColorStatistics(const DrawParams& a,const DrawParams& b){
    return sameColorMeasure(a,b)&&sameColorAxis(a,b)&&a.time==b.time;
}
// Each recipe varies continuous coefficients inside useful ranges. Nothing
// here samples orbit points or changes the density cache or navigation state.
class ColorRandom {
    uint64_t state;
    double next(){state+=UINT64_C(0x9e3779b97f4a7c15);return rand01(state);}
public:
    explicit ColorRandom(uint64_t seed):state(seed){}
    void measure(DrawParams& d){
        d.measureParams={{.65+.60*next(),-.80+1.80*next(),-.60+1.50*next(),-1.50+3.*next()}};
        d.customMeasure=true;
    }
    void palette(DrawParams& d){
        const double base=next(),sign=next()<.5?-1.:1.;
        d.paletteParams={{base,sign*(.12+.42*next()),.65+.30*next(),.20+.40*next(),
            .25+.17*next(),.82+.14*next(),.75+.60*next(),-.55+1.10*next()}};
        d.customPalette=true;
    }
    void axis(DrawParams& d){
        const int dominant=std::min(4,int(5.*next()));
        const double strength=.60+.25*next();
        double rest=0.;
        for(int k=0;k<5;++k)if(k!=dominant){d.axisWeights[k]=.10+next();rest+=d.axisWeights[k];}
        for(int k=0;k<5;++k){
            const double magnitude=k==dominant?strength:(1.-strength)*d.axisWeights[k]/rest;
            d.axisWeights[k]=(next()<.5?-1.:1.)*magnitude;
        }
        d.customAxis=true;
    }
};
// Procedural five-stop palette. Place after hsv() and the DrawParams definition.
// paletteParams: base hue, hue span, start/end saturation, start/end luma,
//                luma curve, hue-path bend. Hue values are measured in turns.
// The luma target uses display-RGB weights, not a linear-light calculation.
// In particular, the hue knob is applied here, before luma correction.
static bool generatedPaletteParamsValid(const std::array<double,8>& p) {
    static constexpr std::array<double,8> lo{{0.,-.65,0.,0.,.08,.35,.5,-.75}};
    static constexpr std::array<double,8> hi{{1., .65,1.,1.,.65,.99,2., .75}};
    for (size_t i=0;i<p.size();++i)
        if (!std::isfinite(p[i]) || p[i]<lo[i] || p[i]>hi[i]) return false;
    return p[5]>=p[4]+.20;
}

static std::array<double,3> generatedPaletteStop(const DrawParams& d,int stop) {
    const auto& p=d.paletteParams; // validated on load; generation uses valid ranges
    const double t=double(std::clamp(stop,0,4))*.25;
    const double smooth=t*t*(3.-2.*t);
    // |bend|<1 keeps the path monotonic, anchored at exactly 0 and 1.
    const double huePosition=t+p[7]*t*(1.-t);
    const double hue=p[0]+p[1]*huePosition+double(d.hue)/256.;
    const double saturation=p[2]+(p[3]-p[2])*smooth;
    auto rgb=hsv(hue,saturation,1.);
    const double target=p[4]+(p[5]-p[4])*std::pow(t,p[6]);
    const double luma=.2126*rgb[0]+.7152*rgb[1]+.0722*rgb[2];
    if (luma>target) {
        const double scale=target/luma;
        for (double& channel:rgb) channel*=scale;
    } else if (luma<target) {
        const double white=(target-luma)/(1.-luma);
        for (double& channel:rgb) channel+=white*(1.-channel);
    }
    // Only roundoff can leave the gamut: scaling or mixing white preserves it.
    for (double& channel:rgb) channel=std::clamp(channel,0.,1.);
    return rgb;
}

// Keep the colorful v1 startup style independent of the numerical preset.
// Existing bookmarks retain their explicitly saved palette, axis and tone.
static int cycle(int index,int count,bool backwards){return (index+(backwards?count-1:1))%count;}

#ifdef USE_CUDA
#define COLOR_FN static __host__ __device__ inline
#else
#define COLOR_FN static inline
#endif
struct ColorSettings {
    float exposure,contrast,time,octave,visitScale;
    int measure,axis,mode,gate,classicTone;
    float stops[5][3];
    float measureParams[4];
    float axisWeights[5];
};
struct ColorRanges {float low,span,white;unsigned occupied;};
struct ColorSample {float density,coordinate,potential,spread;};
COLOR_FN ColorSample colorSample(float visits,float inverse,float potentialSum,float earlySum,float squareSum,ColorSettings opt){
    ColorSample s={0,0,0,0};
    if(visits<=0.f)return s;
    const float base=(1.f-opt.time)*visits+opt.time*inverse;
    const float mass=((1.f-opt.time)*potentialSum+opt.time*earlySum)/16.f;
    const float mean=potentialSum/(16.f*visits);
    const float early=inverse>0.f?earlySum/(16.f*inverse):mean;
    const float variance=fmaxf(0.f,squareSum/(16.f*visits)-mean*mean);
    const float deviation=sqrtf(variance);
    s.potential=base>0.f?mass/base:mean;
    s.spread=deviation/(1.f+mean+deviation);
    switch(opt.measure){
        case 1:s.density=inverse;break;
        case 2:s.density=fmaxf(0.f,visits-inverse);break;
        case 3:s.density=mass;break;
        case 4:s.density=visits*s.spread;break;
        case 5:s.density=visits*(1.f-s.spread);break;
        case 6:s.density=squareSum/16.f;break;
        case 7:s.density=visits/(1.f+mean);break;
        case 8:s.density=4096.f*mean;break;
        case 9:s.density=4096.f*sqrtf(fmaxf(0.f,squareSum/(16.f*visits)));break;
        case 10:s.density=4096.f*deviation;break;
        case 11:s.density=4096.f*fminf(1.f,fmaxf(0.f,inverse/visits));break;
        case 12:{
            // Normalize visit mass before taking powers, so a larger cache
            // cannot change the measure merely by containing more samples.
            if(base<=0.f)break;
            const float d=fmaxf(1.e-30f,base*opt.visitScale/4096.f);
            const float earlyFraction=fminf(1.f,fmaxf(1.f/4096.f,inverse/visits));
            const float logDensity=opt.measureParams[0]*log2f(d)
                +opt.measureParams[1]*log2f(1.f+s.potential)
                +opt.measureParams[2]*log2f(earlyFraction)
                +opt.measureParams[3]*s.spread;
            s.density=4096.f*exp2f(fminf(40.f,fmaxf(-40.f,logDensity)));
            break;
        }
        default:s.density=base;break;
    }
    // Mass views follow the sample-density normalization. Means, RMS,
    // deviation and fractions use a fixed scale so collecting more orbits
    // cannot make the same statistic dimmer. Coherence means scalar consistency.
    if(opt.measure<8 || opt.measure>12)s.density*=opt.visitScale;
    switch(opt.axis){
        case 1:s.coordinate=log1pf(s.potential)/8.31776617f;break;
        case 2:s.coordinate=log1pf(96.f*inverse/visits)/4.57471098f;break;
        case 3:s.coordinate=s.spread;break;
        case 4:s.coordinate=.5f+.5f*(early-mean)/(1.f+mean+early);break;
        case 5:{
            const float descriptors[5]={log2f(1.f+s.density)/48.f,
                log1pf(s.potential)/8.31776617f,
                log1pf(96.f*inverse/visits)/4.57471098f,s.spread,
                .5f+.5f*(early-mean)/(1.f+mean+early)};
            s.coordinate=.5f;
            for(int k=0;k<5;++k)
                s.coordinate+=opt.axisWeights[k]*(fminf(1.f,fmaxf(0.f,descriptors[k]))-.5f);
            break;
        }
        default:s.coordinate=log2f(1.f+s.density)/48.f;break;
    }
    s.coordinate=fminf(1.f,fmaxf(0.f,s.coordinate));
    return s;
}
COLOR_FN unsigned shadePixel(ColorSample s,ColorSettings opt,ColorRanges ranges,float gradient){
    if(s.density<=0.f)return 0xff000000u;
    const float x=fminf(1.f,s.density/ranges.white);
    float value=opt.exposure*(opt.classicTone
        ? asinhf(3.f*x)/1.81844646f
        : powf(log1pf(60.f*x)/4.11087386f,.82f));
    if(opt.mode==2 || opt.mode==4)value*=1.f+opt.contrast*gradient;
    if(opt.mode==3 || opt.mode==4)value*=1.f+.35f*opt.contrast*s.spread;
    if(opt.gate){
        const float z=(log1pf(s.potential)/8.31776617f-opt.octave)/.18f;
        value*=.22f+.78f*expf(-.5f*z*z);
    }
    const float t=fminf(1.f,fmaxf(0.f,.5f+opt.contrast*((s.coordinate-ranges.low)/ranges.span-.5f)));
    const float pos=4.f*t;
    const int k=(int)fminf(3.f,pos);
    const float w=pos-k;
    float rgb[3];
    for(int c=0;c<3;++c)rgb[c]=(1.f-w)*opt.stops[k][c]+w*opt.stops[k+1][c];
    const float gray=.2126f*rgb[0]+.7152f*rgb[1]+.0722f*rgb[2];
    unsigned pixel=0xff000000u;
    for(int c=0;c<3;++c){
        const float color=opt.mode==0?1.f:gray+fminf(1.f,opt.contrast)*(rgb[c]-gray);
        const float channel=fminf(1.f,fmaxf(0.f,value*color));
        unsigned code=(unsigned)(255.f*channel+.5f);
        if(opt.classicTone && channel>0.f && code==0)code=1;
        pixel|=code<<(16-8*c);
    }
    return pixel;
}
COLOR_FN float slopeRelief(float left,float right,float up,float down,float density,float white){
    const float slope=-.0225f*(right-left)-.015f*(down-up);
    return fminf(.35f,fmaxf(-.35f,slope))*fminf(1.f,density/(white*.004f+1.f));
}
#undef COLOR_FN
static_assert(sizeof(ColorSettings)==136 && sizeof(ColorRanges)==16
    && offsetof(ColorSettings,measureParams)==100 && offsetof(ColorSettings,axisWeights)==116,"GPU color ABI");
static ColorSettings colorSettings(const DrawParams& d,const AudioVisual& audio){
    ColorSettings opt{float(d.exposure),float(d.contrastValue()),float(d.time/255.),float(audio.octaveHue),1.f,
                      d.customMeasure?12:d.measure,d.customAxis?5:d.axis,d.mode,int(d.gate&&audio.enabled),int(d.classicTone),{},{},{}};
    for(int k=0;k<4;++k)opt.measureParams[k]=float(d.measureParams[k]);
    for(int k=0;k<5;++k)opt.axisWeights[k]=float(d.axisWeights[k]);
    for(int k=0;k<5;++k){
        if(d.customPalette){
            const auto rgb=generatedPaletteStop(d,k);
            for(int c=0;c<3;++c)opt.stops[k][c]=float(rgb[c]);
            continue;
        }
        uint32_t hex=palettes[d.palette].stops[k];
        double r=((hex>>16)&255)/255.,g=((hex>>8)&255)/255.,b=(hex&255)/255.;
        double hi=std::max({r,g,b}),lo=std::min({r,g,b}),delta=hi-lo;
        double hue=0.;
        if(delta>0.)hue=(hi==r?(g-b)/delta:hi==g?2.+(b-r)/delta:4.+(r-g)/delta)/6.;
        auto rgb=hsv(hue+d.hue/256.,hi>0?delta/hi:0.,hi);
        for(int c=0;c<3;++c)opt.stops[k][c]=float(rgb[c]);
    }
    return opt;
}
// The two 128-bucket histograms describe palette position and log2 density.
class ColorNormalization {
    struct Levels {
        double low=0,high=1,whiteStops=0;
    };
    Levels shown,goal;
    Clock::time_point last{};
    bool settling=false;
    DrawParams lastDraw;
    bool hasLastDraw=false;
    unsigned occupied=0,contributing=0;

    static Levels measure(const uint32_t* bins,unsigned count){
        auto percentile=[&](unsigned offset,double fraction){
            const double rank=fraction*count;
            unsigned below=0;
            for(unsigned k=0;k<128;++k){
                const unsigned n=bins[offset+k];
                if(n && rank<=below+n)return k+(rank-below)/n;
                below+=n;
            }
            return 128.;
        };
        const double lo=percentile(0,.06)/128.,hi=percentile(0,.94)/128.;
        const double center=(lo+hi)*.5,half=std::max(1./128.,(hi-lo)*.5);
        return {center-half,center+half,.5*percentile(128,.995)};
    }
public:
    bool adjusting()const{return settling;}
    unsigned contributingPixels()const{return contributing;}
    // A null measurement advances the clock without rescanning the orbit bins.
    ColorRanges update(const uint32_t* bins,const DrawParams& draw,bool allowSparse=false,Clock::time_point now=Clock::now()){
        if(settling){
            constexpr double responseSeconds=2.;
            const double dt=std::chrono::duration<double>(now-last).count();
            const double a=-std::expm1(-dt/responseSeconds);
            shown.low+=a*(goal.low-shown.low);
            shown.high+=a*(goal.high-shown.high);
            shown.whiteStops+=a*(goal.whiteStops-shown.whiteStops);
        }
        last=now;
        if(bins){
            occupied=bins[256];
            contributing=std::accumulate(bins,bins+128,0u);
            if(contributing && (allowSparse || occupied>=64)){
                // Time already elapsed belonged to the previous target, even after
                // a long pause. A newly measured target starts affecting the next frame.
                goal=measure(bins,contributing);
                const bool measureChanged=!hasLastDraw || !sameColorMeasure(draw,lastDraw);
                if(measureChanged)shown.whiteStops=goal.whiteStops;
                if(measureChanged || !sameColorAxis(draw,lastDraw)){
                    shown.low=goal.low;shown.high=goal.high;
                }
                lastDraw=draw;hasLastDraw=true;
            }
        }
        const double tolerance=.0001*(goal.high-goal.low);
        settling=std::abs(shown.whiteStops-goal.whiteStops)>.0001 ||
                 std::abs(shown.low-goal.low)>tolerance || std::abs(shown.high-goal.high)>tolerance;
        if(!settling)shown=goal;
        return {float(shown.low),float(shown.high-shown.low),float(std::exp2(shown.whiteStops)),occupied};
    }
};

static bool colorizeStructural(const GridSize& grid,const std::vector<uint64_t>& h,std::vector<uint32_t>& pixels,
                              const DrawParams& draw,const AudioVisual& audio,
                              std::vector<ColorSample>& samples,ColorNormalization& normalization,
                              bool refreshStats,bool allowSparse=false){
    const int W=grid.width,H=grid.height,NPIX=grid.count;
    auto opt=colorSettings(draw,audio);
    const unsigned workers=hostWorkers();
    std::array<uint32_t,257> bins{};
    if(refreshStats){
        // Use the mean visit weight of occupied pixels, excluding the brightest.
        // One mean pixel is 4096 histogram units. All five raw
        // planes retain their integer visit statistics.
        uint64_t mass=0,peak=0;
        unsigned occupied=0;
        for(int i=0;i<NPIX;++i){
            mass+=h[i];peak=std::max(peak,h[i]);occupied+=h[i]!=0;
        }
        if(occupied>1){mass-=peak;--occupied;}
        opt.visitScale=mass?4096.f*float(occupied)/float(mass):1.f;
        samples.resize(NPIX);
        std::array<std::array<uint32_t,257>,8> partial{};
        parallelRanges(NPIX,workers,[&](unsigned worker,unsigned first,unsigned end){
            auto& local=partial[worker];
            for(unsigned i=first;i<end;++i){
                auto s=colorSample(float(h[i]),float(h[NPIX+i]),float(h[2*NPIX+i]),float(h[3*NPIX+i]),float(h[4*NPIX+i]),opt);
                samples[i]=s;
                if(h[i])++local[256];
                if(s.density<=0)continue;
                ++local[std::min(127,int(s.coordinate*128.f))];
                ++local[128+std::min(127,int(2.f*std::log2(std::max(1.f,s.density))))];
            }
        });
        for(const auto& local:partial)for(size_t k=0;k<bins.size();++k)bins[k]+=local[k];
    }
    const auto ranges=normalization.update(refreshStats?bins.data():nullptr,draw,allowSparse);
    if(!allowSparse && ranges.occupied<64)return false;
    pixels.resize(NPIX);
    parallelRanges(H,workers,[&](unsigned,unsigned first,unsigned end){
        for(int y=int(first);y<int(end);++y)for(int x=0;x<W;++x){
            int i=y*W+x;float grad=0;
            if((opt.mode==2 || opt.mode==4) && x>0 && x<W-1 && y>0 && y<H-1 &&
               h[i-1] && h[i+1] && h[i-W] && h[i+W]){
                grad=slopeRelief(samples[i-1].potential,samples[i+1].potential,
                    samples[i-W].potential,samples[i+W].potential,samples[i].density,ranges.white);
            }
            pixels[i]=shadePixel(samples[i],opt,ranges,grad);
        }
    });
    return true;
}

// Apply live microphone colors to the persistent histogram display, not to the
// seed records or any histogram bins. No replay is needed for audio changes.
struct AudioColorRecipe {
    double activity=0,saturation=0,octaveHue=0;
    double pitch[3]{},octave[3]{},mix[3]{},chroma[3]{};
    int mode=0,enabled=0;
};
static AudioColorRecipe audioColorRecipe(const AudioVisual& a){
    AudioColorRecipe recipe;
    if(!a.enabled||!a.color)return recipe;
    recipe.activity=std::clamp(3.0*a.overall,0.0,1.0);
    if(recipe.activity<.00001)return recipe;
    recipe.enabled=1;recipe.saturation=std::clamp(a.pitchStrength,0.0,1.0);
    recipe.octaveHue=a.octaveHue;recipe.mode=a.mode%8;
    const auto pitch=hsv(a.pitchHue,.94,1.0),octave=hsv(a.octaveHue,.94,1.0);
    double mag=0;
    for(int k=0;k<3;++k){
        recipe.pitch[k]=pitch[k];recipe.octave[k]=octave[k];
        for(int o=0;o<3;++o)recipe.mix[o]+=a.mixing[k][o];
    }
    for(double v:recipe.mix)mag=std::max(mag,v);
    if(mag>1.e-9)for(double& v:recipe.mix)v/=mag;
    else for(double& v:recipe.mix)v=1;
    for(int pc=0;pc<12;++pc){
        const auto color=hsv(pc/12.0,1.0,1.0);
        for(int k=0;k<3;++k)recipe.chroma[k]+=a.chroma[pc]*color[k];
    }
    const double cm=std::max({recipe.chroma[0],recipe.chroma[1],recipe.chroma[2],1.e-9});
    for(double& v:recipe.chroma)v/=cm;
    return recipe;
}
static BRUHT_DYN uint32_t modulateAudioPixel(uint32_t pixel,const AudioColorRecipe& a){
    if(!a.enabled)return pixel;
    const double activity=a.activity,sat=a.saturation;
    const double src[3]={double((pixel>>16)&255)/255.0,
                         double((pixel>>8)&255)/255.0,double(pixel&255)/255.0};
    double maxv=src[0];if(maxv<src[1])maxv=src[1];if(maxv<src[2])maxv=src[2];
    const double luminance=.2126*src[0]+.7152*src[1]+.0722*src[2];
    double color[3]={src[0],src[1],src[2]};
    const double* tint=nullptr;double amount=0;
    switch(a.mode){
        case 0:
            for(int k=0;k<3;++k)color[k]=src[k]*(1-.5*activity)+activity*.5*a.mix[k]*maxv;
            break;
        case 1:tint=a.pitch;amount=activity*(.35+.55*sat);break;
        case 2:
            for(int k=0;k<3;++k)color[k]=(1-activity*sat)*luminance+activity*sat*src[k];
            break;
        case 3:tint=a.octave;amount=activity*.8;break;
        case 4:for(double& x:color)x*=.5+.5*activity;break;
        case 5:tint=a.chroma;amount=activity*.8;break;
        case 6:tint=a.pitch;amount=activity*(.35+.45*a.octaveHue);break;
        case 7:tint=a.octave;amount=activity*(.2+.7*sat);break;
    }
    if(tint)for(int k=0;k<3;++k)color[k]=(1.0-amount)*color[k]+amount*tint[k]*maxv;
    uint32_t out=0xff000000u;
    for(int k=0;k<3;++k){
        const double v=color[k]<0?0:color[k]>1?1:color[k];
        out|=uint32_t(v*255.0)<<(16-8*k);
    }
    return out;
}
static void modulateAudio(std::vector<uint32_t>& pixels,const AudioVisual& audio){
    const auto recipe=audioColorRecipe(audio);
    if(recipe.enabled)for(auto& pixel:pixels)pixel=modulateAudioPixel(pixel,recipe);
}

static const char* const* glyph(char c){
    using Rows=std::array<const char*,7>;
    static const Rows digits[10]={
        {{"01110","10001","10011","10101","11001","10001","01110"}},
        {{"00100","01100","00100","00100","00100","00100","01110"}},
        {{"01110","10001","00001","00010","00100","01000","11111"}},
        {{"11110","00001","00001","01110","00001","00001","11110"}},
        {{"00010","00110","01010","10010","11111","00010","00010"}},
        {{"11111","10000","11110","00001","00001","10001","01110"}},
        {{"00110","01000","10000","11110","10001","10001","01110"}},
        {{"11111","00001","00010","00100","01000","01000","01000"}},
        {{"01110","10001","10001","01110","10001","10001","01110"}},
        {{"01110","10001","10001","01111","00001","00010","11100"}}
    };
    static const Rows letters[26]={
        {{"01110","10001","10001","11111","10001","10001","10001"}}, // A
        {{"11110","10001","10001","11110","10001","10001","11110"}}, // B
        {{"01111","10000","10000","10000","10000","10000","01111"}}, // C
        {{"11110","10001","10001","10001","10001","10001","11110"}}, // D
        {{"11111","10000","10000","11110","10000","10000","11111"}}, // E
        {{"11111","10000","10000","11110","10000","10000","10000"}}, // F
        {{"01111","10000","10000","10111","10001","10001","01111"}}, // G
        {{"10001","10001","10001","11111","10001","10001","10001"}}, // H
        {{"01110","00100","00100","00100","00100","00100","01110"}}, // I
        {{"00111","00010","00010","00010","10010","10010","01100"}}, // J
        {{"10001","10010","10100","11000","10100","10010","10001"}}, // K
        {{"10000","10000","10000","10000","10000","10000","11111"}}, // L
        {{"10001","11011","10101","10101","10001","10001","10001"}}, // M
        {{"10001","11001","10101","10011","10001","10001","10001"}}, // N
        {{"01110","10001","10001","10001","10001","10001","01110"}}, // O
        {{"11110","10001","10001","11110","10000","10000","10000"}}, // P
        {{"01110","10001","10001","10001","10101","10010","01101"}}, // Q
        {{"11110","10001","10001","11110","10100","10010","10001"}}, // R
        {{"01111","10000","10000","01110","00001","00001","11110"}}, // S
        {{"11111","00100","00100","00100","00100","00100","00100"}}, // T
        {{"10001","10001","10001","10001","10001","10001","01110"}}, // U
        {{"10001","10001","10001","10001","10001","01010","00100"}}, // V
        {{"10001","10001","10001","10101","10101","10101","01010"}}, // W
        {{"10001","10001","01010","00100","01010","10001","10001"}}, // X
        {{"10001","10001","01010","00100","00100","00100","00100"}}, // Y
        {{"11111","00001","00010","00100","01000","10000","11111"}}  // Z
    };
    static const Rows minus={{"00000","00000","00000","11111","00000","00000","00000"}};
    static const Rows dot={{"00000","00000","00000","00000","00000","01100","01100"}};
    static const Rows colon={{"00000","01100","01100","00000","01100","01100","00000"}};
    static const Rows slash={{"00001","00001","00010","00100","01000","10000","10000"}};
    static const Rows space={{"00000","00000","00000","00000","00000","00000","00000"}};
    static const Rows punctuation[]={
        {{"00000","00100","00100","11111","00100","00100","00000"}}, // +
        {{"00000","00000","11111","00000","11111","00000","00000"}}, // =
        {{"01110","01000","01000","01000","01000","01000","01110"}}, // [
        {{"01110","00010","00010","00010","00010","00010","01110"}}, // ]
        {{"00010","00100","01000","01000","01000","00100","00010"}}, // (
        {{"01000","00100","00010","00010","00010","00100","01000"}}, // )
        {{"00000","00000","00000","00000","00000","00110","00100"}}, // ,
        {{"00000","00110","00110","00000","00110","00100","01000"}}, // ;
        {{"00110","00110","00100","00000","00000","00000","00000"}}, // '
        {{"00010","00100","01000","10000","01000","00100","00010"}}, // <
        {{"01110","10001","00001","00010","00100","00000","00100"}}, // ?
    };
    static constexpr char marks[]="+=[](),;'<?";
    if(c>='a' && c<='z')c=char(c-'a'+'A');
    if(c>='0'&&c<='9')return digits[c-'0'].data();
    if(c>='A'&&c<='Z')return letters[c-'A'].data();
    if(c=='-')return minus.data();
    if(c=='.')return dot.data();
    if(c==':')return colon.data();
    if(c=='/')return slash.data();
    if(c==' ')return space.data();
    for(size_t i=0;i<std::size(punctuation);++i)if(c==marks[i])return punctuation[i].data();
    return punctuation[std::size(punctuation)-1].data();
}
#ifndef SEDONIBRUHT_NO_SDL
static void drawText(SDL_Renderer* r,int x,int y,const std::string& s,int size){
    SDL_SetRenderDrawColor(r,240,244,255,255);
    float scaleX=1,scaleY=1;SDL_RenderGetScale(r,&scaleX,&scaleY);
    const bool scaled=scaleX!=1.f||scaleY!=1.f;
    // Round shared glyph edges in drawable pixels. Scaling many separate 1px
    // rectangles otherwise leaves gaps between adjacent strokes at fractional
    // menu/HUD scales, making readable bitmap letters look dotted.
    if(scaled)SDL_RenderSetScale(r,1,1);
    const int start=x;
    for(char c:s){
        if(c=='\n'){y+=size*9;x=start;continue;}
        auto rows=glyph(c);
        for(int yy=0;yy<7;++yy)for(int xx=0;xx<5;++xx)
            if(rows[yy][xx]=='1'){
                const int left=int(std::lround((x+xx*size)*scaleX));
                const int top=int(std::lround((y+yy*size)*scaleY));
                const int right=int(std::lround((x+(xx+1)*size)*scaleX));
                const int bottom=int(std::lround((y+(yy+1)*size)*scaleY));
                SDL_Rect pixel{left,top,right-left,bottom-top};
                if(pixel.w>0&&pixel.h>0)SDL_RenderFillRect(r,&pixel);
            }
        x+=size*6;
    }
    if(scaled)SDL_RenderSetScale(r,scaleX,scaleY);
}
// Navigation uses aligned coordinate rows. Memory and runtime rows stay
// in a narrow column. Each panel owns its texture, visibility and page.
class HudPanel {
    SDL_Texture* texture=nullptr;
    int width=0,height=0;
    const bool horizontal;
    std::vector<uint32_t> bitmap;
public:
    bool visible=true;
    int page=0,pages=1;
    explicit HudPanel(bool top):horizontal(top){}
    ~HudPanel(){clear();}
    void clear(){if(texture)SDL_DestroyTexture(texture);texture=nullptr;}
    void turnPage(bool backwards){if(visible)page=cycle(page,pages,backwards);}
    static int textColumns(int width,float scale){return std::max(0,int((width/scale-4)/6));}
    SDL_Rect draw(SDL_Renderer* renderer,SDL_Rect area,float scale,const std::vector<std::vector<std::string>>& sections){
        const int cols=std::min(horizontal?std::numeric_limits<int>::max():30,textColumns(area.w,scale));
        const int rows=int((area.h/scale-4)/9);
        if(cols<1 || rows<1)return {area.x,area.y,0,0};
        std::vector<std::vector<std::string>> screens;
        // A section starts a new page even when the drawable has room to spare.
        // Keep all four navigation rows available; its page hint goes inline.
        const int per=horizontal || rows==1?rows:rows-1;
        for(const auto& section:sections){
            std::vector<std::string> wrapped;
            for(const auto& field:section){
                size_t first=0;
                while(field.size()-first>size_t(cols)){
                    size_t end=field.rfind(' ',first+cols);
                    if(end<=first || end==std::string::npos)end=first+cols;
                    wrapped.push_back(field.substr(first,end-first));
                    first=field.find_first_not_of(' ',end);
                    if(first==std::string::npos){first=field.size();break;}
                }
                if(first<field.size())wrapped.push_back(field.substr(first));
            }
            for(int start=0;start<int(wrapped.size());start+=per){
                const int end=std::min(start+per,int(wrapped.size()));
                screens.emplace_back(wrapped.begin()+start,wrapped.begin()+end);
            }
        }
        if(screens.empty())return {area.x,area.y,0,0};
        pages=int(screens.size());page=std::clamp(page,0,pages-1);
        auto& shown=screens[page];
        if(pages>1){
            const std::string hint=std::string(horizontal?"I ":"CTRL+I ")+std::to_string(page+1)+"/"+std::to_string(pages);
            if(!horizontal && rows>1)shown.push_back(hint);
            else if(shown.back().size()+4+hint.size()<=size_t(cols))shown.back()+="    "+hint;
        }
        int longest=1;
        for(const auto& line:shown)longest=std::max(longest,int(line.size()));
        const int w=6*std::min(cols,longest)+4,h=int(shown.size())*9+4;
        if(!texture || w>width || h>height){
            clear();width=std::max(w,width);height=std::max(h,height);
            texture=SDL_CreateTexture(renderer,SDL_PIXELFORMAT_ARGB8888,SDL_TEXTUREACCESS_STREAMING,width,height);
            if(!texture)throw std::runtime_error(SDL_GetError());
            SDL_SetTextureBlendMode(texture,SDL_BLENDMODE_BLEND);
        }
        bitmap.assign(size_t(w)*h,0xc3000000u);
        for(size_t j=0;j<shown.size();++j){
            const uint32_t ink=shown[j][0]=='['?0xffa7d6ffu:0xfff0f4ffu;
            for(int i=0;i<std::min(cols,int(shown[j].size()));++i){
                auto shape=glyph(shown[j][i]);
                for(int y=0;y<7;++y)for(int x=0;x<5;++x)if(shape[y][x]=='1')
                    bitmap[(2+j*9+y)*w+2+i*6+x]=ink;
            }
        }
        SDL_Rect src{0,0,w,h},dst{area.x,area.y,int(std::lround(w*scale)),int(std::lround(h*scale))};
#if SDL_VERSION_ATLEAST(2,0,12)
        SDL_SetTextureScaleMode(texture,scale==std::floor(scale)?SDL_ScaleModeNearest:SDL_ScaleModeLinear);
#endif
        SDL_UpdateTexture(texture,&src,bitmap.data(),w*4);
        SDL_RenderCopy(renderer,texture,&src,&dst);
        return dst;
    }
};

static SDL_Rect displayRect(SDL_Renderer* r){
    int w=900,h=900;SDL_GetRendererOutputSize(r,&w,&h);
    return {0,0,std::max(1,w),std::max(1,h)};
}
#endif // SEDONIBRUHT_NO_SDL
// Probe the occupied hidden-coordinate range using original orbit seeds.
// Only samples within the current visible 2D viewport contribute; quantiles
// suppress isolated very short/long outliers and avoid dead-black animation spans.
struct DepthSpan {double lo=-.18,hi=.38;};
static bool occupiedDepth(const std::vector<Seed>& seeds,const Frame& f,
                          const Reproject& rp,DepthSpan& result){
    std::vector<double> depths;
    depths.reserve(50000);
    const size_t count=std::min<size_t>(seeds.size(),4096);
    if(count<32)return false;
    for(size_t k=0;k<count;++k){
        const Seed& s=seeds[k];
        if(!s.escape)continue;
        HostOrbitCursor orbit(s.point,f);
        for(uint32_t t=0;t<s.escape;++t){
            const Sedenion q=orbit.advance();
            const double u=dot(q,f.axes[0])-rp.view.centerU;
            const double v=dot(q,f.axes[1])-rp.view.centerV;
            if(std::abs(u)>rp.view.span*.5*rp.grid->width/rp.grid->shortSide || std::abs(v)>rp.view.span*.5*rp.grid->height/rp.grid->shortSide)continue;
            const double z=dot(q,f.axes[rp.normal(0)]);
            if(std::isfinite(z))depths.push_back(z);
            if(depths.size()>=80000)break;
        }
        if(depths.size()>=80000)break;
    }
    if(depths.size()<16)return false;
    std::sort(depths.begin(),depths.end());
    const double lo=depths[size_t(.05*(depths.size()-1))];
    const double hi=depths[size_t(.95*(depths.size()-1))];
    // Pad the observed range to keep the edge of the structure visible.
    const double pad=std::max(.06,.10*(hi-lo));
    result.lo=std::max(-4.0,lo-pad);
    result.hi=std::min(4.0,hi+pad);
    if(result.hi-result.lo<.1){
        const double center=(result.lo+result.hi)*.5;
        result.lo=center-.05;result.hi=center+.05;
    }
    return true;
}

struct Scene {
    const char* name;
    int parameterPlane,offsetDirection,viewPlane;
    double real,magnitude,centerV,span,sigma,thickness;
};
// Centers and spans below are in projected sedenion coordinates.
static constexpr Scene scenes[]={
    {"CLASSIC",       0,2,0, 0.,  0.,  -.5, 3.2, .18,.50},
    {"QUATERNION TWIST",      0,2,0, .22,.35,  -.5, 3.0, .18,.50},
    {"OCTONION CORE",      2,3,2, .16,.20,   0., 2.9, .22,.50},
    {"CANONICAL TWIST",  3,3,4, .20,.35, -.22, 2.8, .26,.50},
    {"ZERO DIVISOR",  0,2,0, .12,.65,-1.12, 1.10,.32,.55},
    {"BASIS E8",      5,6,6, .40,.36, -.27, 2.5, .40,.75},
    {"NEAR ZERO",  6,7,7, .10,.42,  -.3, 3.1, .30,.60},
    {"TRANSVERSE FAN",  7,8,8,-.20,.55,   0., 2.6, .42,.65}
};
static constexpr SampleDomain defaultDomain=SampleDomain::CameraPotential;
struct ImageSettings {
    int level=6;
    double depthMix=.5;
};
enum class OrbitRenderOrder { Relevant, Recent, Newest, Oldest };
static const char* orbitRenderOrderName(OrbitRenderOrder order){
    switch(order){
    case OrbitRenderOrder::Relevant:return "RELEVANT";
    case OrbitRenderOrder::Recent:return "RECENT VIEW";
    case OrbitRenderOrder::Newest:return "NEWEST";
    case OrbitRenderOrder::Oldest:return "OLDEST";
    }
    return "RELEVANT";
}
static OrbitRenderOrder parseOrbitRenderOrder(const std::string& value){
    if(value=="relevant")return OrbitRenderOrder::Relevant;
    if(value=="recent"||value=="recent-view")return OrbitRenderOrder::Recent;
    if(value=="newest")return OrbitRenderOrder::Newest;
    if(value=="oldest")return OrbitRenderOrder::Oldest;
    throw std::runtime_error("--render-order requires relevant, recent, newest or oldest");
}
// Storage destinations are local launch choices, never navigation parameters.
// The working directory is the default. Cache errors may fall back to RAM,
// never to an implicit home, temporary, or alternate storage directory.
namespace storage_paths {
namespace fs=std::filesystem;
static fs::path prepareDirectory(const std::string& requested,const char* purpose){
    if(requested.empty())throw std::runtime_error(std::string(purpose)+" directory is empty; choose an explicit storage destination");
    const auto resolved=fs::weakly_canonical(fs::absolute(fs::u8path(requested)));
    fs::create_directories(resolved);
    const auto directory=fs::canonical(resolved);
    if(!fs::is_directory(directory))throw std::runtime_error(std::string(purpose)+" path is not a directory: "+directory.u8string());
    return directory;
}
static std::string shellArgument(const std::string& value){
#ifdef _WIN32
    // _popen uses cmd.exe. These characters can be expanded inside quotes;
    // reject them instead of interpreting an output directory as a command.
    if(value.find_first_of("\"%!\r\n")!=std::string::npos)
        throw std::runtime_error("Recording directory contains characters unsupported by the Windows encoder shell");
    return '"'+value+'"';
#else
    std::string out="'";
    for(char c:value){if(c=='\'')out+="'\\''";else out+=c;}
    return out+"'";
#endif
}
static std::string reserveMovie(const std::string& requested){
    const auto directory=prepareDirectory(requested,"recording");
    std::time_t now=std::time(nullptr);std::tm date{};
#ifdef _WIN32
    if(localtime_s(&date,&now)!=0)throw std::runtime_error("Cannot obtain recording date");
#else
    if(!localtime_r(&now,&date))throw std::runtime_error("Cannot obtain recording date");
#endif
    char base[80];
    if(!std::strftime(base,sizeof(base),"sedonibruht_%Y-%m-%d_%H%M%S",&date))
        throw std::runtime_error("Cannot format recording date");
    for(unsigned n=0;n<10000;++n){
        const auto path=directory/(std::string(base)+(n?"_"+std::to_string(n):"")+".mkv");
        const auto name=path.u8string();(void)shellArgument(name); // Reject unsupported names before reserving a file.
#ifdef _WIN32
        const int fd=_wopen(path.c_str(),_O_WRONLY|_O_CREAT|_O_EXCL|_O_BINARY|_O_NOINHERIT,_S_IREAD|_S_IWRITE);
        if(fd>=0){_close(fd);return name;}
#else
        const int fd=::open(path.c_str(),O_CREAT|O_EXCL|O_WRONLY|O_CLOEXEC,0666);
        if(fd>=0){::close(fd);return name;}
#endif
        if(errno!=EEXIST)throw std::system_error(errno,std::generic_category(),"create recording in "+directory.u8string());
    }
    throw std::runtime_error("Too many recordings share this timestamp");
}
}

// Interactive display choices belong to this machine. They never follow
// bookmarks or tours and do not change the scout or benchmark grid.
struct DisplaySettings{
    static constexpr int autoSize=900;
    static constexpr int maxSide=16384; // must also round-trip in stored grids
    int maxWidth=autoSize,maxHeight=autoSize,hz=20;

    void setSize(const std::string& size){
        if(size=="auto"){maxWidth=maxHeight=autoSize;return;}
        if(size=="native"){maxWidth=maxHeight=maxSide;return;}
        const auto x=size.find('x');
        if(x==std::string::npos)throw std::runtime_error("--render-size requires auto, native or WIDTHxHEIGHT");
        auto side=[](const std::string& value){
            if(value.empty()||value.find_first_not_of("0123456789")!=std::string::npos)
                throw std::runtime_error("--render-size requires WIDTHxHEIGHT");
            const auto n=std::stoul(value);
            if(n<1||n>maxSide)throw std::runtime_error("--render-size dimensions must be 1..16384");
            return int(n);
        };
        maxWidth=side(size.substr(0,x));maxHeight=side(size.substr(x+1));
    }
    // Scale w by h into the x by y box, rounding to the nearest pixel.
    static std::pair<int,int> fitBox(int w,int h,int x,int y){
        if(int64_t(x)*h<=int64_t(y)*w)
            return {x,std::max(1,int((int64_t(x)*h+w/2)/w))};
        return {std::max(1,int((int64_t(y)*w+h/2)/h)),y};
    }
    std::pair<int,int> fit(int w,int h,int textureWidth=0,int textureHeight=0)const{
        if(w<1||h<1)throw std::runtime_error("Empty drawable");
        const int x=std::min({w,maxWidth,textureWidth>0?textureWidth:w});
        const int y=std::min({h,maxHeight,textureHeight>0?textureHeight:h});
        return fitBox(w,h,x,y);
    }
    struct Bounds{int x,y,w,h;};
    static Bounds imageArea(int w,int h,const GridSize& grid){
        // A frozen texture can outlive a resize. Use identical bounds for
        // drawing and mouse mapping even when the new output changes shape.
        const auto [x,y]=fitBox(grid.width,grid.height,w,h);
        if(w-x<=1&&h-y<=1)return {0,0,w,h};
        return {(w-x)/2,(h-y)/2,x,y};
    }
    Clock::time_point deadline(Clock::time_point start)const{
        return start+std::chrono::ceil<Clock::duration>(std::chrono::duration<double>(1./hz));
    }
};

struct Options{
    DisplaySettings display;
    // Local scout execution settings never alter saved numerical parameters.
    std::string scoutDir;
    unsigned scoutBudget=8192;
    int scoutWidth=384,scoutHeight=216;
    std::string seedImage,depthMap,depthModel;
    bool invertDepth=false,explicitDepthMix=false,useSobel=false;
    int entropyWindow=8;
    double splitThreshold=.02;
    ImageSettings image;
    std::shared_ptr<const image_seed::Fields> imageFields;
    bool cpu=false,cuda=false,opencl=false,noSIMD=false,headless=false,noGenerate=false,adaptive=true;
    bool record=true,sessionReplay=true,hostDisplay=false,transferStats=false;
    size_t seeds=100000,active=8192,cacheMB=128,diskCacheMB=8192;
    std::string cacheDir=".",recordDir=".";
    unsigned blockSeeds=65536,generationMBs=64;
    OrbitRenderOrder renderOrder=OrbitRenderOrder::Relevant;
    double responsiveness=.5;
    int maxIter=1200,frames=100,preset=1;
    std::string historyPath="sedonibruht-navigation.history",bookmarkPath="sedonibruht-bookmarks.txt",restorePath,replayPath,uiScreenshot;
    double replayRate=1.;
    int restoreIndex=-1,uiPage=0;bool selfTest=false;
    std::string vendor="any";
    SampleDomain domain=defaultDomain;
};
static Options parseOptions(int argc,char** argv){
    Options p;bool explicitDomain=false,imageOption=false;
    for(int i=1;i<argc;++i){
        std::string a=argv[i];
        auto val=[&]()->std::string{if(i+1>=argc)throw std::runtime_error("Missing value for "+a);return argv[++i];};
        auto number=[&](){std::string s=val();size_t end=0;auto n=std::stoull(s,&end);
            if(s.empty()||s.front()=='-'||end!=s.size())throw std::runtime_error("Invalid value for "+a);
            return n;};
        if(a=="--transfer-stats")p.transferStats=true;
        else if(a=="--host-display")p.hostDisplay=true;
        else if(a=="--render-size")p.display.setSize(val());
        else if(a=="--fps"){
            const auto n=number();
            if(n<10||n>240)throw std::runtime_error("--fps requires 10..240");
            p.display.hz=int(n);
        }
        else if(a=="--record=true")p.record=true;
        else if(a=="--record=false")p.record=false;
        else if(a=="--session-replay=true")p.sessionReplay=true;
        else if(a=="--session-replay=false")p.sessionReplay=false;
        else if(a=="--session-replay"){
            const auto choice=val();
            if(choice!="true"&&choice!="false")throw std::runtime_error("--session-replay requires true or false");
            p.sessionReplay=choice=="true";
        }
        else if(a=="--seed-image" || a=="--" || (!a.empty() && a.front()!='-')){
            if(!p.seedImage.empty())throw std::runtime_error("Supply one seed image");
            p.seedImage=(a=="--seed-image" || a=="--")?val():a;
            if(p.seedImage.empty())throw std::runtime_error("Seed image path is empty");
        }
        else if(a=="--seed-detail"){
            const auto mode=val();
            if(mode!="gain" && mode!="sobel")throw std::runtime_error("--seed-detail requires gain or sobel");
            p.useSobel=mode=="sobel";imageOption=true;
        }else if(a=="--entropy-window"){
            const auto n=number();
            if(n<4 || n>64 || n%2)throw std::runtime_error("--entropy-window requires an even size from 4 to 64");
            p.entropyWindow=int(n);imageOption=true;
        }else if(a=="--split-threshold"){
            const auto value=val();char* end=nullptr;
            const double bits=std::strtod(value.c_str(),&end);
            if(value.empty()||end!=value.c_str()+value.size()||!std::isfinite(bits)||bits<0||bits>2)
                throw std::runtime_error("--split-threshold must be between 0 and 2 bits");
            p.splitThreshold=bits;imageOption=true;
        }
        else if(a=="--depth-map"){p.depthMap=val();imageOption=true;}
        else if(a=="--depth-model"){p.depthModel=val();imageOption=true;}
        else if(a=="--invert-depth"){p.invertDepth=true;imageOption=true;}
        else if(a=="--depth-level"){
            auto level=number();
            if(level>image_seed::maxLevel)throw std::runtime_error("--depth-level range is 0..9");
            p.image.level=int(level);imageOption=true;
        }else if(a=="--depth-mix"){
            const auto value=val();char* end=nullptr;const double mix=std::strtod(value.c_str(),&end);
            if(value.empty()||end!=value.c_str()+value.size()||!std::isfinite(mix)||mix<0||mix>1)
                throw std::runtime_error("--depth-mix must be a number from 0 to 1");
            p.image.depthMix=mix;p.explicitDepthMix=true;imageOption=true;
        }
        else if(a=="--history")p.historyPath=val();
        else if(a=="--bookmarks")p.bookmarkPath=val();
        else if(a=="--restore")p.restorePath=val();
        else if(a=="--replay")p.replayPath=val();
        else if(a=="--replay-rate"){
            const auto value=val();size_t end=0;p.replayRate=std::stod(value,&end);
            if(end!=value.size()||!std::isfinite(p.replayRate)||p.replayRate<1./64||p.replayRate>64)
                throw std::runtime_error("--replay-rate requires a number from 0.015625 to 64");
        }
        else if(a=="--bookmark-index")p.restoreIndex=std::stoi(val());
        else if(a=="--self-test")p.selfTest=true;
        else if(a=="--scout"){
            p.scoutDir=val();
            if(p.scoutDir.empty())throw std::runtime_error("--scout requires an output directory");
        }
        else if(a=="--scout-budget"){
            const auto n=number();
            if(n<256||n>262144)throw std::runtime_error("--scout-budget range is 256..262144 candidates");
            p.scoutBudget=unsigned(n);
        }
        else if(a=="--scout-size"){
            const auto size=val();const auto x=size.find('x');
            auto dimension=[&](const std::string& value){
                if(value.empty()||value.find_first_not_of("0123456789")!=std::string::npos)
                    throw std::runtime_error("--scout-size requires WIDTHxHEIGHT");
                size_t used=0;const auto n=std::stoul(value,&used);
                if(used!=value.size()||n<32||n>1920)throw std::runtime_error("Scout dimensions must be 32..1920");
                return int(n);
            };
            if(x==std::string::npos)throw std::runtime_error("--scout-size requires WIDTHxHEIGHT");
            p.scoutWidth=dimension(size.substr(0,x));p.scoutHeight=dimension(size.substr(x+1));
        }
        else if(a=="--ui-screenshot"){p.uiScreenshot=val();p.record=false;p.sessionReplay=false;}
        else if(a=="--ui-page")p.uiPage=std::stoi(val());
        else if(a=="--cpu")p.cpu=true;
        else if(a=="--cuda")p.cuda=true;
        else if(a=="--opencl")p.opencl=true;
        else if(a=="--no-simd")p.noSIMD=true;
        else if(a=="--gpu")p.vendor=val();
        else if(a=="--seeds")p.seeds=number();
        else if(a=="--active")p.active=number();
        else if(a=="--max-iter")p.maxIter=std::stoi(val());
        else if(a=="--preset")p.preset=std::stoi(val());
        else if(a=="--frames")p.frames=std::stoi(val());
        else if(a=="--headless")p.headless=true;
        else if(a=="--no-generate")p.noGenerate=true;
        else if(a=="--uniform")p.adaptive=false;
        else if(a=="--cache-mb")p.cacheMB=number();
        else if(a=="--disk-cache-mb")p.diskCacheMB=number();
        else if(a=="--generation-mb-s"){
            const auto n=number();
            if(n>4096)throw std::runtime_error("--generation-mb-s range is 0..4096 MiB/s (0 disables byte-rate pacing)");
            p.generationMBs=unsigned(n);
        }
        else if(a=="--render-order")p.renderOrder=parseOrbitRenderOrder(val());
        else if(a.rfind("--render-order=",0)==0)p.renderOrder=parseOrbitRenderOrder(a.substr(15));
        else if(a=="--responsiveness"){
            const std::string value=val();size_t end=0;
            p.responsiveness=std::stod(value,&end);
            if(end!=value.size() || !(p.responsiveness>=0 && p.responsiveness<=1))
                throw std::runtime_error("--responsiveness requires a number in 0..1");
        }
        else if(a=="--transition-ms")throw std::runtime_error("The timed fade was replaced by --responsiveness 0..1 (default 0.5)");
        else if(a=="--cache-dir"){
            p.cacheDir=val();if(p.cacheDir.empty())throw std::runtime_error("--cache-dir requires a storage directory");
        }
        else if(a=="--record-dir"){
            p.recordDir=val();if(p.recordDir.empty())throw std::runtime_error("--record-dir requires a storage directory");
        }
        else if(a=="--block-seeds"){
            auto n=number();
            if(n<256||n>1048576)throw std::runtime_error("--block-seeds range is 256..1048576");
            p.blockSeeds=unsigned(n);
        }else if(a=="--domain"){
            explicitDomain=true;
            auto s=val();
            if(s=="camera")p.domain=SampleDomain::CameraPotential;
            else if(s=="classic")p.domain=SampleDomain::ClassicDisk;
            else if(s=="disk")p.domain=SampleDomain::Disk;
            else if(s=="rect"||s=="rectangle")p.domain=SampleDomain::Rectangle;
            else throw std::runtime_error("--domain requires camera, classic, disk or rect");
        }else if(a=="--version"||a=="-V"){std::cout<<"Sedonibruht "<<BRUHT_VERSION<<"\n";std::exit(0);}
        else if(a=="--help"||a=="-h"){
            std::cout<<"Sedonibruht "<<BRUHT_VERSION<<"\n"
                "  --cuda | --opencl [--gpu any|intel|amd|nvidia] | --cpu\n"
                "  --host-display forces the CPU-staged display path for comparison or driver fallback.\n"
                "  --render-size auto|native|WIDTHxHEIGHT (interactive grid limit, auto fits inside 900x900)\n"
                "  --fps 10..240 (interactive display target, default 20 Hz)\n"
                "  --cache-mb 128 --disk-cache-mb 8192 (0 disables disk) [--cache-dir PATH]\n"
                "  --generation-mb-s 64 (interactive MiB/s, 0..4096; 0 disables byte-rate pacing)\n"
                "  --transfer-stats prints CUDA transfer bytes/calls, sampled GPU copy time and host waits.\n"
                "  Transfer timing never waits solely for a sample; device copies and recording are separate.\n"
                "  Presentation credits and bounded batches remain active; headless generation is unrestricted.\n"
                "  --block-seeds 65536 --max-iter 1200 --preset 1..8 (default 1, classic)\n"
                "  --render-order relevant|recent|newest|oldest (default relevant; Ctrl+B cycles)\n"
                "  --record=true|false (interactive video, default true, requires ffmpeg)\n"
                "  --cache-dir PATH --record-dir PATH (both default to the working directory)\n"
                "  Replays, history, bookmarks and screenshots also default to the working directory.\n"
                "  Storage errors never redirect output to another directory.\n"
                "  Storage directories, cache budgets and generation pacing remain local on bookmark/replay restore.\n"
                "  Scout/self-test open no orbit archive or video; headless opens no video.\n"
                "  --responsiveness 0.5 (0 = steadiest, 1 = immediate; PgUp/PgDn)\n"
                "  --domain camera|classic|disk|rect --uniform --no-generate\n"
                "  [--seed-image] FILE [--depth-map GRAYSCALE | --depth-model ONNX] [--invert-depth]\n"
                "  --seed-detail gain|sobel (default gain) --entropy-window 8 (even, 4..64 analysis pixels)\n"
                "  --split-threshold 0.02 (bits, range 0..2; split if gain exceeds threshold within the level cap)\n"
                "  --depth-mix 0..1 (default 0.5 with depth, 0 without; 1 = proximity only)\n"
                "  --depth-level 0..9 (default 6 = 64 x 64 maximum depth tiles; image detail up to 512 x 512)\n"
                "  1/2 change depth level, Shift+1/2 change depth mix. Image mode follows the camera rectangle.\n"
                "  --headless --seeds 100000 --frames 100 --active 8192\n"
                "  --scout DIR [--scout-budget 8192] [--scout-size 384x216]\n"
                "  CPU scout reads exact commands from stdin; help lists geometry/color controls.\n"
                "  preview/refine compute on demand; mark/undo restore parameters and retained inputs.\n"
                "  Every scout session records a native .replay plus completed preview .params files.\n"
                "  Build with -DSEDONIBRUHT_NO_SDL for scout/benchmark use without SDL headers.\n"
                "  --history FILE --bookmarks FILE --restore FILE [--bookmark-index N]\n"
                "  --replay FILE [--replay-rate 1] plays a history, bookmark collection, or .replay file.\n"
                "  Ctrl+Space pauses replay; Ctrl+- / Ctrl+= halve/double its rate (1/64x..64x).\n"
                "  Each interactive run saves a dated whole-session .replay automatically.\n"
                "  --session-replay=true|false (default true; independent of video recording).\n"
                "  Ctrl+Shift+D starts/stops an additional replay clip; idle holds are retained.\n"
                "  Navigation takes over; Tab inspection holds the replay clock. Rendering is regenerated.\n"
                "  --self-test runs navigation, input and parameter round-trip checks without opening a window.\n"
                "  --self-test --cuda also checks native CUDA contrast/audio kernels (requires a CUDA build/device).\n"
                "  R or View/Twist buttons select what the mouse edits; strength is preserved.\n"
                "  Drag the live strength slider (0..90 degrees); 0 resets, 20 gives a starting point.\n"
                "  Drag the direction pad with left/right; middle horizontal drag turns the third axis.\n"
                "  H hides/shows navigation HUD and live Twist controls; Tab also exposes all controls.\n"
                "  T/Y/U cycle measure/palette/color axis; Shift reverses.\n"
                "  Ctrl+T/Y/U generate measure/palette/axis parameters; saved in bookmarks and replays.\n"
                "  F selects hue/contrast/time; [ / ] adjust it. P changes shading. - / = change exposure.\n"
                "  T has 12 measures: visits, early, late, scalar mass, spread mass, coherent mass,\n"
                "  scalar energy, low-scalar mass, mean, RMS, deviation, and early fraction.\n"
                "  Scalar means escape potential for square maps, visit age for twisted maps.\n"
                "  Energy sums squared scalars; coherent mass favors a narrow scalar distribution.\n"
                "  Early fraction is the weighted mean of 1/n, not a time-cutoff count.\n"
                "  Mean/RMS/deviation/fraction views are independent of accumulated sample mass.\n"
                "  Ctrl+R runs the reverse-orbit effect; R alone switches View/Twist mode.\n"
                "  Ctrl+D saves all parameters. Tab cycles controls/navigation/view; Esc closes a menu.\n"
                "  Ctrl+S / F12 saves a lossless dated screenshot in the working directory.\n"
                "  Ctrl+B cycles block render order; Ctrl+Shift+B reverses. B still toggles audio notes.\n"
                "  Recent prioritizes the latest sampling view; newest prioritizes the latest block.\n"
                "  Relevant estimates sampling-view overlap. Moving previews use resident blocks first.\n"
                "  These shortcuts also work while a Tab menu is open.\n"
                "  Ctrl+left rolls the camera; View-mode middle drag also rolls. Left drag pans.\n"
                "  Right drag turns. Scroll to zoom at the cursor.\n"
                "  Hold W/S forward/back, A/D strafe left/right, Q/E down/up; Shift is 50x finer.\n"
                "  Flight uses physical key positions and equal speed on diagonals, in both modes.\n"
                "  9/0 adjust q0 real; Alt+9/0 adjust its imaginary magnitude. Shift adjusts finely.\n"
                "  Ctrl+G toggles audio color (G spectrum); Ctrl+P toggles full projection (P shading).\n"
                "  Backquote cycles banks; Ctrl+1..4 select a bank. Shift reverses cycles or adjusts finely.\n"
                "  Ctrl/Alt/Ctrl+Alt select navigation pairs for mouse gestures and W/S.\n"
                "  Modified wheel or W/S travel along the selected pair's first axis.\n"
                "  Twist: right drag steers XY, middle horizontal drag turns the third axis; wheel is strength.\n"
                "  Alt+[ / Alt+] change twist strength in either mode; zero strength is the identity.\n"
                "  Ctrl+backquote cycles unit maps; Ctrl+Alt+backquote cycles signs; Shift reverses.\n";
            std::exit(0);
        }else throw std::runtime_error("Unknown option: "+a);
    }
    if(!p.uiScreenshot.empty()){p.record=false;p.sessionReplay=false;}
    if(!p.scoutDir.empty()&&(p.headless||!p.replayPath.empty()||p.cuda||p.opencl||p.vendor!="any"||!p.uiScreenshot.empty()))
        throw std::runtime_error("--scout is a CPU command session; omit --headless, --replay, GPU and UI capture options");
    if(!p.replayPath.empty()&&(!p.restorePath.empty()||p.restoreIndex!=-1||p.headless))
        throw std::runtime_error("--replay is interactive and cannot be combined with --restore, --bookmark-index or --headless");
    if(p.uiPage<0||p.uiPage>2||p.restoreIndex < -1)throw std::runtime_error("Invalid UI page/bookmark index");
    if(int(p.cpu)+int(p.cuda)+int(p.opencl)>1)throw std::runtime_error("Choose one backend");
    if(!p.cacheMB||p.cacheMB>65536||p.diskCacheMB>1048576||!p.active||p.maxIter<MIN_ESCAPE_STEPS||p.maxIter>20000||
       p.frames<1||p.preset<1||p.preset>8)throw std::runtime_error("Invalid cache, iteration, preset or benchmark size");
    if(imageOption&&p.seedImage.empty())throw std::runtime_error("Image sampling options require --seed-image FILE");
    if(!p.depthMap.empty()&&!p.depthModel.empty())throw std::runtime_error("Choose either --depth-map or --depth-model");
    if(!p.seedImage.empty()){
        if(explicitDomain||!p.adaptive)throw std::runtime_error("--seed-image selects its own sampling domain and distribution. Omit --domain and --uniform.");
        p.domain=SampleDomain::Image;
    }
    return p;
}

static void displaySettingsSelfTest(){
    auto require=[](bool ok,const char* why){if(!ok)throw std::runtime_error(std::string("Display settings: ")+why);};
    auto parse=[](std::vector<std::string> args){
        std::vector<char*> argv;
        for(auto& s:args)argv.push_back(s.data());
        return parseOptions(int(argv.size()),argv.data()).display;
    };
    using Size=std::pair<int,int>;
    const auto d=parse({"sedonibruht"});
    require(d.fit(900,900)==Size{900,900}&&d.fit(2160,2160)==Size{900,900},"square");
    require(d.fit(3840,2160)==Size{900,506}&&d.fit(1080,1920)==Size{506,900},"landscape and portrait");
    require(d.fit(640,360)==Size{640,360}&&d.fit(8192,1)==Size{900,1},"small drawable");
    require(d.fit(1920,1080,512,512)==Size{512,288},"renderer texture limit");
    const auto frozen=d.imageArea(900,900,GridSize(640,360));
    require(frozen.x==0&&frozen.y==197&&frozen.w==900&&frozen.h==506,"centered frozen image");
    const auto custom=parse({"sedonibruht","--fps","40","--render-size","1280x720"});
    require(custom.fit(2560,1440)==Size{1280,720}&&custom.fit(1000,1000)==Size{720,720},"custom box");
    require(parse({"sedonibruht","--render-size","native"}).fit(3840,2160)==Size{3840,2160},"native");
    require(parse({"sedonibruht","--render-size","native","--render-size","auto"}).fit(1920,1080)==Size{900,506},"auto");
    const Clock::time_point start{};
    require(d.deadline(start)==start+std::chrono::milliseconds(50)&&
            custom.deadline(start)==start+std::chrono::milliseconds(25),"frame pacing");
    for(const auto& arg:{"0x20","15x","12xx5","-100x1","16385x900","1.5x2","oops"}){
        try{parse({"sedonibruht","--render-size",arg});}catch(const std::exception&){continue;}
        require(false,"bad render size accepted");
    }
    for(const auto& arg:{"9","241","-1","20Hz"}){
        try{parse({"sedonibruht","--fps",arg});}catch(const std::exception&){continue;}
        require(false,"bad display rate accepted");
    }
    std::cout<<"Interactive render bounds, aspect ratio, display pacing and overrides: PASS\n";
}

// Resolve only destinations used by this execution mode. Run before the
// producer starts; lazy cache opens and movie reservations check again.
static void prepareStorage(Options& o){
    if(o.selfTest||!o.scoutDir.empty())return;
    if(o.diskCacheMB && o.cacheDir.empty())
        throw std::runtime_error("Disk cache requires --cache-dir PATH; use --disk-cache-mb 0 for RAM only.");
    if(o.record && !o.headless && o.recordDir.empty())
        throw std::runtime_error("Video recording requires --record-dir PATH; use --record=false to disable it.");
    if(o.diskCacheMB){
        o.cacheDir=storage_paths::prepareDirectory(o.cacheDir,"orbit disk cache").u8string();
        std::cout<<"Orbit disk cache: "<<o.cacheDir<<" ("<<o.diskCacheMB<<" MiB limit)\n";
    }
    if(o.record&&!o.headless){
        o.recordDir=storage_paths::prepareDirectory(o.recordDir,"recording").u8string();
        std::cout<<"Video recordings: "<<o.recordDir<<'\n';
    }
}

static void preset(SedenionParams& p,int index){
    const auto& scene=scenes[index-1];
    p=SedenionParams{};
    p.parameterPlane=scene.parameterPlane;p.offsetDirection=scene.offsetDirection;p.viewPlane=scene.viewPlane;
    p.offsetReal=scene.real;p.offsetMagnitude=scene.magnitude;
    p.slabMode=(index==1 || index==5 || index==6 || index==8)?0:2;p.thickness=scene.thickness;
}
// Reset only the world-to-screen transform and projection settings. A freely
// placed q0 and the sampling plane belong to the generator and survive O.
static void homeCamera(int index,SedenionParams& p,Frame& f,Reproject& r){
    const auto& scene=scenes[index-1];
    p.viewPlane=scene.viewPlane;p.thickness=scene.thickness;
    const bool fullProjection=index==1 || index==5 || index==6 || index==8;
    p.slabMode=fullProjection?0:2;
    Frame axes=makeFrame(p);
    f.axes=axes.axes;
    auto grid=r.grid;r=Reproject{};r.grid=std::move(grid);r.view.centerV=0;
    if(index==5)rotateCamera(f,r,0,2,.56);
    if(index==6)rotateCamera(f,r,1,2,.54);
    if(index==8){rotateCamera(f,r,0,2,.25);rotateCamera(f,r,1,3,.15);}
    r.view={0,scene.centerV,scene.span};r.sigma=scene.sigma;
    r.depthMode=fullProjection?2:1;r.slabMode=p.slabMode;r.thickness=p.thickness;
}

struct SeedStorage {
    std::unique_ptr<Seed[]> host;
    std::shared_ptr<void> device;
};
using Storage=std::shared_ptr<SeedStorage>;
enum class OrbitTransferRole { Display, Generation };
// Archive reads either own ordinary CPU storage or borrow a backend's bounded
// staging span. restoreBlock completes consumption before that span is reused.
struct HostSeedBuffer {
    std::unique_ptr<Seed[]> owned;
    Seed* ptr=nullptr;
    HostSeedBuffer()=default;
    explicit HostSeedBuffer(unsigned n):owned(new Seed[n]),ptr(owned.get()){}
    explicit HostSeedBuffer(Seed* borrowed):ptr(borrowed){}
};
struct FrameContrast {
    unsigned contributing=0;
    double mean=0,rms=0,edgeRms=0;
    static BRUHT_DYN unsigned luminanceCode(uint32_t pixel){
        return 54*((pixel>>16)&255)+183*((pixel>>8)&255)+19*(pixel&255);
    }
    static BRUHT_DYN unsigned sampleCount(int width,int height){
        return unsigned(width<64?width:64)*unsigned(height<64?height:64);
    }
    static BRUHT_DYN void samplePair(int width,int height,unsigned sample,int& index,int& other){
        const int nx=width<64?width:64,ny=height<64?height:64;
        const int i=int(sample%nx),j=int(sample/nx);
        const int x0=int(int64_t(i)*width/nx),x1=int(int64_t(i+1)*width/nx);
        const int y0=int(int64_t(j)*height/ny),y1=int(int64_t(j+1)*height/ny);
        const uint64_t hash=hash64(sample);
        const int x=x0+int(uint32_t(hash)%unsigned(x1-x0));
        const int y=y0+int(uint32_t(hash>>32)%unsigned(y1-y0));
        index=y*width+x;other=index;
        if(((i+j)%2==0 || height==1) && width>1)other+=x+1<width?1:-1;
        else if(height>1)other+=y+1<height?width:-width;
    }
    static FrameContrast fromSums(uint64_t sum,uint64_t squares,uint64_t edges,unsigned samples,unsigned bins){
        const double n=samples,mean=double(sum)/(256.*n);
        return {bins,mean,std::sqrt(std::max(0.,double(squares)/(65536.*n)-mean*mean)),
                          std::sqrt(double(edges)/(65536.*n))};
    }
    static FrameContrast measure(const GridSize& g,const std::vector<uint32_t>& rgb,unsigned bins){
        uint64_t sum=0,squares=0,edges=0;
        const auto n=sampleCount(g.width,g.height);
        for(unsigned k=0;k<n;++k){
            int index=0,other=0;samplePair(g.width,g.height,k,index,other);
            const uint64_t a=luminanceCode(rgb[index]);
            const int64_t edge=int64_t(a)-luminanceCode(rgb[other]);
            sum+=a;squares+=a*a;edges+=uint64_t(edge*edge);
        }
        return fromSums(sum,squares,edges,n,bins);
    }
    double difference(const FrameContrast& b)const{
        // Near black, a few display codes (or a few bins) carry little evidence.
        auto relative=[](double a,double b,double floor){return std::abs(a-b)/std::max({a,b,floor});};
        return std::max({relative(contributing,b.contributing,64.),relative(mean,b.mean,4.),
                         relative(rms,b.rms,6.),relative(edgeRms,b.edgeRms,6.)});
    }
};

struct OrbitBackend {
private:
    GridPtr activeGrid=initialGrid();
    virtual void allocateGrid(const GridSize&)=0;
public:
    GridPtr grid()const{return std::atomic_load(&activeGrid);}
    void resizeGrid(const GridPtr& next){
        allocateGrid(*next); // stage all buffers before committing their dimensions
        std::atomic_store(&activeGrid,next);normalization={};
    }
    ColorNormalization normalization; // accessed only by the drawing thread
    virtual ~OrbitBackend()=default;
    virtual const char* name()const=0;
    virtual std::string transferReport(){return {};}
    virtual uint64_t cacheLimit()const{return UINT64_MAX;}
    virtual unsigned batchSize()const=0;
    virtual Storage allocate(unsigned n){
        auto s=std::make_shared<SeedStorage>();s->host=std::make_unique<Seed[]>(n);return s;
    }
    // Generation and append run on the producer thread. Display reads only a
    // previously published prefix. Fixed allocations keep those pointers stable.
    virtual unsigned generate(SeedStorage&,uint64_t first,unsigned trials,const Frame&,const Reproject&,int,PotentialProposal&)=0;
    virtual void reclassify(SeedStorage&,const SeedStorage&,unsigned,const Frame&,const Reproject&,int)=0;
    virtual void append(SeedStorage& dst,unsigned at,const SeedStorage& src,unsigned first,unsigned n){
        std::copy_n(src.host.get()+first,n,dst.host.get()+at);
    }
    virtual void inspect(const SeedStorage& s,unsigned at,unsigned n,Seed* out,OrbitTransferRole=OrbitTransferRole::Display){
        std::copy_n(s.host.get()+at,n,out);
    }
    // The returned span is consumed synchronously by the archive writer before
    // another producer operation may reuse backend staging storage.
    virtual const Seed* downloadBlock(const SeedStorage& s,unsigned n,std::vector<Seed>& fallback){
        fallback.resize(n);inspect(s,0,n,fallback.data(),OrbitTransferRole::Generation);return fallback.data();
    }
    virtual HostSeedBuffer restoreStaging(unsigned n,OrbitTransferRole){return HostSeedBuffer(n);}
    virtual Storage restoreBlock(HostSeedBuffer seeds,unsigned n,OrbitTransferRole){
        auto s=std::make_shared<SeedStorage>();
        if(seeds.owned)s->host=std::move(seeds.owned);
        else{s->host=std::make_unique<Seed[]>(n);std::copy_n(seeds.ptr,n,s->host.get());}
        return s;
    }
    static unsigned hostProbe(const Seed* seeds,unsigned n,unsigned samples,const Frame& f,const Reproject& r){
        unsigned hits=0;
        for(unsigned j=0;j<samples;++j){
            const Seed& s=seeds[((2ull*j+1)*n)/(2ull*samples)];
            if(!s.escape)continue;
            HostOrbitCursor orbit(s.point,f);
            for(unsigned k=0;k<s.escape;++k){
                const Sedenion q=orbit.advance();
                if(inView(q,f,r)){++hits;break;}
            }
        }
        return hits;
    }
    virtual unsigned probe(const SeedStorage& block,unsigned n,unsigned samples,const Frame& f,const Reproject& r){
        return hostProbe(block.host.get(),n,samples,f,r);
    }
    // Retained points outlive their original dynamics. Re-evaluate a bounded
    // display slice without changing the immutable source block or transferring
    // its payload to the CPU. GPU backends override these two operations.
    virtual unsigned probeRetained(const SeedStorage& block,unsigned n,unsigned samples,const Frame& f,const Reproject& r,int limit){
        if(!block.host)throw std::runtime_error("Backend has no retained-point probe");
        samples=std::min({n,samples,128u});unsigned hits=0;
        const auto q0=packPoint(f.q0);
        for(unsigned j=0;j<samples;++j){
            const Seed& original=block.host[((2ull*j+1)*n)/(2ull*samples)];
            const Seed seed=classifySeed(original.point,original.weight,q0,f.dynamics,float(f.bailout2),limit,minEscape(f));
            HostOrbitCursor orbit(seed.point,f);
            for(unsigned step=0;step<seed.escape;++step){
                const auto q=orbit.advance();
                // q1 contains the launch footprint; relevance measures the
                // orbit's subsequent contribution to this particular view.
                if(step&&inView(q,f,r)){++hits;break;}
            }
        }
        return hits;
    }
    virtual void clear()=0;
    virtual void replay(const SeedStorage&,unsigned first,unsigned n,const Frame&,const Reproject&)=0;
    virtual void replayRetained(const SeedStorage& block,unsigned first,unsigned n,const Frame& f,const Reproject& r,int limit){
        if(!block.host)throw std::runtime_error("Backend has no retained-point replay");
        SeedStorage current;current.host=std::make_unique<Seed[]>(n);const auto q0=packPoint(f.q0);
        for(unsigned j=0;j<n;++j){
            const Seed& original=block.host[first+j];
            current.host[j]=classifySeed(original.point,original.weight,q0,f.dynamics,float(f.bailout2),limit,minEscape(f));
        }
        replay(current,0,n,f,r);
    }
    virtual bool color(std::vector<uint32_t>&,const DrawParams&,const AudioVisual&,bool refreshStats,bool allowSparse=false)=0;
    // Interactive CUDA can publish directly into graphics memory. The host
    // path remains available for CPU/OpenCL, headless work and driver fallback.
    virtual bool devicePresentation()const{return false;}
    virtual void* presentationStream()const{return nullptr;}
    virtual bool colorDevice(FrameContrast&,const DrawParams&,const AudioVisual&,bool,bool=false){return false;}
    virtual void publishDevice(void*,const AudioVisual&){throw std::runtime_error("Device presentation is unavailable");}
};
class CpuBackend final:public OrbitBackend {
    std::vector<ColorSample> samples;
    std::vector<uint64_t> hist=std::vector<uint64_t>(5ull*initialGrid()->count);
    void allocateGrid(const GridSize& g)override{std::vector<uint64_t>(5ull*g.count).swap(hist);samples.clear();}
    struct Painter{
        std::vector<uint64_t>& h;
        const Frame& f;
        const Reproject& r;
        bool parallel;
        bool operator()(const Seed& s,Sedenion q,uint32_t n,uint32_t pot,uint64_t salt)const{
            VisitContrib v;
            if(!evaluateVisit(q,f,r,n,s.weight,pot,hash64(uint64_t(n-1)^salt),v))return false;
            for(unsigned k=0;k<5;++k){
                uint64_t& dst=h[k*r.grid->count+v.pixel];
                const auto delta=v.channel[k];
                if(parallel)__atomic_fetch_add(&dst,delta,__ATOMIC_RELAXED);
                else dst+=delta;
            }
            return true;
        }
    };
    static void replayRange(const Seed* seeds,unsigned n,const Painter& paint,int classificationLimit=0){
        const bool square=paint.f.dynamics.kernel==DynamicsKernel::Square;
        const auto q0=packPoint(paint.f.q0);
        for(unsigned j=0;j<n;++j){
            const auto& f=paint.f;
            const Seed& original=seeds[j];
            const Seed s=classificationLimit?classifySeed(original.point,original.weight,q0,f.dynamics,
                float(f.bailout2),classificationLimit,minEscape(f)):original;
            if(!s.escape)continue;
            HostOrbitCursor orbit(s.point,f);
            const auto pot=square?potentialCode(s.logPotential):0u;auto hash=seedSalt(s);
            for(unsigned k=1;k<=s.escape;++k){
                paint(s,orbit.advance(),k,orbitColorCode(pot,k,square),hash);
            }
        }
    }
public:
    // Retain the old CLI constructor argument; every CPU path now uses FP32.
    explicit CpuBackend(bool /*legacyNoSIMD*/){}
    const char* name()const override{return "CPU FP32";}
    unsigned batchSize()const override{return 8192;}
    void clear()override{std::fill(hist.begin(),hist.end(),0);}
    unsigned generate(SeedStorage& out,uint64_t first,unsigned n,const Frame& f,const Reproject& r,
                      int limit,PotentialProposal& proposal)override{
        const Frame basis=samplingFrame(f,r,proposal.domainCode());
        const SeedPoint q0=packPoint(f.q0);
        const int minimum=minEscape(f);
        const unsigned nw=hostWorkers();
        std::vector<std::vector<std::pair<unsigned,float>>> feedback(nw);
        parallelRanges(n,nw,[&](unsigned worker,unsigned begin,unsigned end){
            auto& records=feedback[worker];records.reserve(end-begin);
            for(unsigned j=begin;j<end;++j){
                float u,v,w;size_t cell;proposal.sample(first+j,u,v,w,&cell);
                const SeedPoint c=packPoint(basis.c0+basis.e1*u+basis.e2*v);
                out.host[j]=classifySeed(c,w,q0,f.dynamics,float(f.bailout2),limit,minimum);
                if(out.host[j].escape)records.emplace_back(unsigned(cell),std::min(1.f,out.host[j].escape/140.f));
            }
        });
        bool any=false;
        for(auto& group:feedback)for(auto cell:group){proposal.observeImage(cell.first,cell.second);any=true;}
        if(any)proposal.finishFeedback();
        return n; // retain every attempted point before any classification
    }
    void reclassify(SeedStorage& out,const SeedStorage& in,unsigned n,const Frame& f,const Reproject&,int limit)override{
        const SeedPoint q0=packPoint(f.q0);
        const int minimum=minEscape(f);
        parallelRanges(n,hostWorkers(),[&](unsigned,unsigned begin,unsigned end){
            for(unsigned j=begin;j<end;++j){
                const Seed seed=in.host[j];
                out.host[j]=classifySeed(seed.point,seed.weight,q0,f.dynamics,float(f.bailout2),limit,minimum);
            }
        });
    }
    void replay(const SeedStorage& s,unsigned first,unsigned n,const Frame& f,const Reproject& r)override{
        unsigned nw=n<256?1:hostWorkers();
        Painter paint{hist,f,r,nw>1};
        parallelRanges(n,nw,[&](unsigned,unsigned a,unsigned b){
            const Seed* p=s.host.get()+first+a;
            replayRange(p,b-a,paint);
        });
    }
    void replayRetained(const SeedStorage& s,unsigned first,unsigned n,const Frame& f,const Reproject& r,int limit)override{
        const unsigned nw=n<256?1:hostWorkers();Painter paint{hist,f,r,nw>1};
        parallelRanges(n,nw,[&](unsigned,unsigned a,unsigned b){
            replayRange(s.host.get()+first+a,b-a,paint,limit);
        });
    }
    bool color(std::vector<uint32_t>& px,const DrawParams& d,const AudioVisual& audio,bool refreshStats,bool allowSparse=false)override{
        return colorizeStructural(*grid(),hist,px,d,audio,samples,normalization,refreshStats,allowSparse);
    }
};
struct AtlasFeedback{
    std::vector<PotentialProposal::PackedCell> cells,stagingCells;
    std::shared_ptr<const image_seed::Atlas> uploadedImage;
    int uploadedDomain=-1;
    // Camera contours and image atlases are immutable. Other distributions
    // need an upload only when their packed probabilities actually change.
    // Domain changes invalidate the shared device atlas even when an earlier
    // image object or contour is selected again.
    const std::vector<image_seed::PackedCell>* prepare(PotentialProposal& p){
        const int domain=p.domainCode();
        if(domain==int(SampleDomain::Image)){
            if(uploadedDomain==domain&&uploadedImage==p.imageAtlas)return nullptr;
            uploadedDomain=domain;uploadedImage=p.imageAtlas;return uploadedImage.get();
        }
        if(domain==int(SampleDomain::CameraPotential)&&uploadedDomain==domain)return nullptr;
        auto& next=stagingCells;
        p.pack(next);
        const bool unchanged=uploadedDomain==domain&&next.size()==cells.size()&&
            (next.empty()||std::memcmp(next.data(),cells.data(),next.size()*sizeof(next[0]))==0);
        uploadedImage.reset();uploadedDomain=domain;
        if(unchanged)return nullptr;
        cells.swap(next);return &cells;
    }
    unsigned cellCount()const{return unsigned(uploadedImage?uploadedImage->size():cells.size());}
    std::array<unsigned,8193> counts{};
    std::array<unsigned,8192> sums{};
    unsigned finish(PotentialProposal& proposal,unsigned trials){
        if(counts[0]>trials)throw std::runtime_error("Invalid GPU acceptance count");
        if(proposal.fixedDistribution())return counts[0];
        if(counts[0])for(unsigned i=0;i<cells.size();++i){
            if(auto n=counts[i+1])proposal.observeImage(i,double(sums[i])/(4096.*n),n);
        }
        if(counts[0])proposal.finishFeedback();
        return counts[0];
    }
};
static_assert(sizeof(PotentialProposal::PackedCell)==16 && sizeof(Seed)==80,"GPU buffer layout");

#ifdef USE_OPENCL
static const char* OPENCL_SOURCE=R"CLC(
#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable
typedef struct {float point[16];uint escape;float weight,logPotential;uint flags;} Seed;
typedef struct {float16 u;int kind,dimension,family;uint supportMask;float lowerGrowth,fullLowerGrowth,tensorScale;} DynamicsPlan;
DynamicsPlan makeDynamics(float16 unit,int kind,int dim,int family,uint mask,float growth,float fullGrowth,float tensorScale){
    DynamicsPlan p={unit,kind,dim,family,mask,growth,fullGrowth,tensorScale};return p;
}
#define SeedBoundCrossed 1u
#define SeedExcursion 2u
#define SeedReturned 4u
#define SeedIterationLimit 8u
#define SeedNumericalLimit 16u
#define SeedInteriorShortcut 32u
#define SeedPlanFallback 64u
#define SeedCycleClosed 128u
inline float dynFM(float a,float b,float c){return fma(a,b,c);}
inline bool dynFinite(float a){return a==a && fabs(a)<=3.402823466e38f;}
inline float dynNorm2(float16 q){
    float n=0.f;
    for(int i=0;i<16;++i)n=dynFM(q[i],q[i],n);
    return n;
}
inline float16 dynSquare(float16 q,float16 c){
    float16 r=(float16)(0.f);float real=q[0]*q[0];
    for(int i=1;i<16;++i)real=dynFM(-q[i],q[i],real);
    r[0]=real+c[0];const float twice=2.f*q[0];
    for(int i=1;i<16;++i)r[i]=dynFM(twice,q[i],c[i]);
    return r;
}
    // Exact identity: (q*u)*q = 2*Re(q*u)*q - |q|^2*conj(u) - [u,q,q].
    // The integer-generated associator correction vanishes on alternative subalgebras.
    inline float16 dynCanonical2(float16 q,float16 c,float16 u){
        float scalar=0.f,norm=0.f;
        scalar=dynFM(q[0],u[0],scalar);
        scalar=dynFM(q[1],-u[1],scalar);
        scalar+=scalar;
        norm=dynFM(q[0],q[0],norm);
        norm=dynFM(q[1],q[1],norm);
        float16 s=(float16)(0.f),r=(float16)(0.f);r[0]=c[0];r[1]=c[1];
        s[0]=dynFM(scalar,q[0],-norm*u[0]);
        s[1]=dynFM(scalar,q[1],norm*u[1]);
        r[0]=dynFM(s[0],u[0],r[0]);
        r[0]=dynFM(s[1],u[1],r[0]);
        r[1]=dynFM(s[1],u[0],r[1]);
        r[1]=dynFM(-s[0],u[1],r[1]);
        return r;
    }

    // Exact identity: (q*u)*q = 2*Re(q*u)*q - |q|^2*conj(u) - [u,q,q].
    // The integer-generated associator correction vanishes on alternative subalgebras.
    inline float16 dynCanonical4(float16 q,float16 c,float16 u){
        float scalar=0.f,norm=0.f;
        scalar=dynFM(q[0],u[0],scalar);
        scalar=dynFM(q[1],-u[1],scalar);
        scalar+=scalar;
        norm=dynFM(q[0],q[0],norm);
        norm=dynFM(q[1],q[1],norm);
        norm=dynFM(q[2],q[2],norm);
        norm=dynFM(q[3],q[3],norm);
        float16 s=(float16)(0.f),r=(float16)(0.f);r[0]=c[0];r[1]=c[1];r[2]=c[2];r[3]=c[3];
        s[0]=dynFM(scalar,q[0],-norm*u[0]);
        s[1]=dynFM(scalar,q[1],norm*u[1]);
        s[2]=scalar*q[2];
        s[3]=scalar*q[3];
        r[0]=dynFM(s[0],u[0],r[0]);
        r[0]=dynFM(s[1],u[1],r[0]);
        r[1]=dynFM(s[1],u[0],r[1]);
        r[1]=dynFM(-s[0],u[1],r[1]);
        r[2]=dynFM(s[2],u[0],r[2]);
        r[2]=dynFM(-s[3],u[1],r[2]);
        r[3]=dynFM(s[3],u[0],r[3]);
        r[3]=dynFM(s[2],u[1],r[3]);
        return r;
    }

    // Exact identity: (q*u)*q = 2*Re(q*u)*q - |q|^2*conj(u) - [u,q,q].
    // The integer-generated associator correction vanishes on alternative subalgebras.
    inline float16 dynCanonical8(float16 q,float16 c,float16 u){
        float scalar=0.f,norm=0.f;
        scalar=dynFM(q[0],u[0],scalar);
        scalar=dynFM(q[1],-u[1],scalar);
        scalar=dynFM(q[8],-u[8],scalar);
        scalar=dynFM(q[9],-u[9],scalar);
        scalar=dynFM(q[10],-u[10],scalar);
        scalar+=scalar;
        norm=dynFM(q[0],q[0],norm);
        norm=dynFM(q[1],q[1],norm);
        norm=dynFM(q[2],q[2],norm);
        norm=dynFM(q[3],q[3],norm);
        norm=dynFM(q[8],q[8],norm);
        norm=dynFM(q[9],q[9],norm);
        norm=dynFM(q[10],q[10],norm);
        norm=dynFM(q[11],q[11],norm);
        float16 s=(float16)(0.f),r=(float16)(0.f);r[0]=c[0];r[1]=c[1];r[2]=c[2];r[3]=c[3];r[8]=c[8];r[9]=c[9];r[10]=c[10];r[11]=c[11];
        s[0]=dynFM(scalar,q[0],-norm*u[0]);
        s[1]=dynFM(scalar,q[1],norm*u[1]);
        s[2]=scalar*q[2];
        s[3]=scalar*q[3];
        s[8]=dynFM(scalar,q[8],norm*u[8]);
        s[9]=dynFM(scalar,q[9],norm*u[9]);
        s[10]=dynFM(scalar,q[10],norm*u[10]);
        s[11]=scalar*q[11];
        r[0]=dynFM(s[0],u[0],r[0]);
        r[0]=dynFM(s[1],u[1],r[0]);
        r[0]=dynFM(s[8],u[8],r[0]);
        r[0]=dynFM(s[9],u[9],r[0]);
        r[0]=dynFM(s[10],u[10],r[0]);
        r[1]=dynFM(s[1],u[0],r[1]);
        r[1]=dynFM(-s[0],u[1],r[1]);
        r[1]=dynFM(s[9],u[8],r[1]);
        r[1]=dynFM(-s[8],u[9],r[1]);
        r[1]=dynFM(-s[11],u[10],r[1]);
        r[2]=dynFM(s[2],u[0],r[2]);
        r[2]=dynFM(-s[3],u[1],r[2]);
        r[2]=dynFM(s[10],u[8],r[2]);
        r[2]=dynFM(s[11],u[9],r[2]);
        r[2]=dynFM(-s[8],u[10],r[2]);
        r[3]=dynFM(s[3],u[0],r[3]);
        r[3]=dynFM(s[2],u[1],r[3]);
        r[3]=dynFM(s[11],u[8],r[3]);
        r[3]=dynFM(-s[10],u[9],r[3]);
        r[3]=dynFM(s[9],u[10],r[3]);
        r[8]=dynFM(s[8],u[0],r[8]);
        r[8]=dynFM(-s[9],u[1],r[8]);
        r[8]=dynFM(-s[0],u[8],r[8]);
        r[8]=dynFM(s[1],u[9],r[8]);
        r[8]=dynFM(s[2],u[10],r[8]);
        r[9]=dynFM(s[9],u[0],r[9]);
        r[9]=dynFM(s[8],u[1],r[9]);
        r[9]=dynFM(-s[1],u[8],r[9]);
        r[9]=dynFM(-s[0],u[9],r[9]);
        r[9]=dynFM(-s[3],u[10],r[9]);
        r[10]=dynFM(s[10],u[0],r[10]);
        r[10]=dynFM(s[11],u[1],r[10]);
        r[10]=dynFM(-s[2],u[8],r[10]);
        r[10]=dynFM(s[3],u[9],r[10]);
        r[10]=dynFM(-s[0],u[10],r[10]);
        r[11]=dynFM(s[11],u[0],r[11]);
        r[11]=dynFM(-s[10],u[1],r[11]);
        r[11]=dynFM(-s[3],u[8],r[11]);
        r[11]=dynFM(-s[2],u[9],r[11]);
        r[11]=dynFM(s[1],u[10],r[11]);
        return r;
    }

    // Exact identity: (q*u)*q = 2*Re(q*u)*q - |q|^2*conj(u) - [u,q,q].
    // The integer-generated associator correction vanishes on alternative subalgebras.
    inline float16 dynCanonical16(float16 q,float16 c,float16 u){
        float scalar=0.f,norm=0.f;
        scalar=dynFM(q[0],u[0],scalar);
        scalar=dynFM(q[1],-u[1],scalar);
        scalar=dynFM(q[8],-u[8],scalar);
        scalar=dynFM(q[9],-u[9],scalar);
        scalar=dynFM(q[10],-u[10],scalar);
        scalar+=scalar;
        norm=dynFM(q[0],q[0],norm);
        norm=dynFM(q[1],q[1],norm);
        norm=dynFM(q[2],q[2],norm);
        norm=dynFM(q[3],q[3],norm);
        norm=dynFM(q[4],q[4],norm);
        norm=dynFM(q[5],q[5],norm);
        norm=dynFM(q[6],q[6],norm);
        norm=dynFM(q[7],q[7],norm);
        norm=dynFM(q[8],q[8],norm);
        norm=dynFM(q[9],q[9],norm);
        norm=dynFM(q[10],q[10],norm);
        norm=dynFM(q[11],q[11],norm);
        norm=dynFM(q[12],q[12],norm);
        norm=dynFM(q[13],q[13],norm);
        norm=dynFM(q[14],q[14],norm);
        norm=dynFM(q[15],q[15],norm);
        float16 s=(float16)(0.f),r=c;
        s[0]=dynFM(scalar,q[0],-norm*u[0]);
        s[1]=dynFM(scalar,q[1],norm*u[1]);
        s[1]=dynFM(2.0f*u[10],q[4]*q[15],s[1]);
        s[1]=dynFM(-2.0f*u[10],q[5]*q[14],s[1]);
        s[1]=dynFM(2.0f*u[10],q[6]*q[13],s[1]);
        s[1]=dynFM(-2.0f*u[10],q[7]*q[12],s[1]);
        s[2]=scalar*q[2];
        s[2]=dynFM(-2.0f*u[9],q[4]*q[15],s[2]);
        s[2]=dynFM(2.0f*u[9],q[5]*q[14],s[2]);
        s[2]=dynFM(-2.0f*u[9],q[6]*q[13],s[2]);
        s[2]=dynFM(2.0f*u[9],q[7]*q[12],s[2]);
        s[3]=scalar*q[3];
        s[3]=dynFM(2.0f*u[9],q[4]*q[14],s[3]);
        s[3]=dynFM(2.0f*u[9],q[5]*q[15],s[3]);
        s[3]=dynFM(-2.0f*u[9],q[6]*q[12],s[3]);
        s[3]=dynFM(-2.0f*u[9],q[7]*q[13],s[3]);
        s[3]=dynFM(-2.0f*u[10],q[4]*q[13],s[3]);
        s[3]=dynFM(2.0f*u[10],q[5]*q[12],s[3]);
        s[3]=dynFM(2.0f*u[10],q[6]*q[15],s[3]);
        s[3]=dynFM(-2.0f*u[10],q[7]*q[14],s[3]);
        s[4]=scalar*q[4];
        s[4]=dynFM(2.0f*u[9],q[2]*q[15],s[4]);
        s[4]=dynFM(-2.0f*u[9],q[3]*q[14],s[4]);
        s[4]=dynFM(2.0f*u[9],q[6]*q[11],s[4]);
        s[4]=dynFM(-2.0f*u[9],q[7]*q[10],s[4]);
        s[4]=dynFM(-2.0f*u[10],q[1]*q[15],s[4]);
        s[4]=dynFM(2.0f*u[10],q[3]*q[13],s[4]);
        s[4]=dynFM(-2.0f*u[10],q[5]*q[11],s[4]);
        s[4]=dynFM(2.0f*u[10],q[7]*q[9],s[4]);
        s[5]=scalar*q[5];
        s[5]=dynFM(-2.0f*u[9],q[2]*q[14],s[5]);
        s[5]=dynFM(-2.0f*u[9],q[3]*q[15],s[5]);
        s[5]=dynFM(2.0f*u[9],q[6]*q[10],s[5]);
        s[5]=dynFM(2.0f*u[9],q[7]*q[11],s[5]);
        s[5]=dynFM(2.0f*u[10],q[1]*q[14],s[5]);
        s[5]=dynFM(-2.0f*u[10],q[3]*q[12],s[5]);
        s[5]=dynFM(2.0f*u[10],q[4]*q[11],s[5]);
        s[5]=dynFM(-2.0f*u[10],q[6]*q[9],s[5]);
        s[6]=scalar*q[6];
        s[6]=dynFM(2.0f*u[9],q[2]*q[13],s[6]);
        s[6]=dynFM(2.0f*u[9],q[3]*q[12],s[6]);
        s[6]=dynFM(-2.0f*u[9],q[4]*q[11],s[6]);
        s[6]=dynFM(-2.0f*u[9],q[5]*q[10],s[6]);
        s[6]=dynFM(-2.0f*u[10],q[1]*q[13],s[6]);
        s[6]=dynFM(-2.0f*u[10],q[3]*q[15],s[6]);
        s[6]=dynFM(2.0f*u[10],q[5]*q[9],s[6]);
        s[6]=dynFM(2.0f*u[10],q[7]*q[11],s[6]);
        s[7]=scalar*q[7];
        s[7]=dynFM(-2.0f*u[9],q[2]*q[12],s[7]);
        s[7]=dynFM(2.0f*u[9],q[3]*q[13],s[7]);
        s[7]=dynFM(2.0f*u[9],q[4]*q[10],s[7]);
        s[7]=dynFM(-2.0f*u[9],q[5]*q[11],s[7]);
        s[7]=dynFM(2.0f*u[10],q[1]*q[12],s[7]);
        s[7]=dynFM(2.0f*u[10],q[3]*q[14],s[7]);
        s[7]=dynFM(-2.0f*u[10],q[4]*q[9],s[7]);
        s[7]=dynFM(-2.0f*u[10],q[6]*q[11],s[7]);
        s[8]=dynFM(scalar,q[8],norm*u[8]);
        s[9]=dynFM(scalar,q[9],norm*u[9]);
        s[10]=dynFM(scalar,q[10],norm*u[10]);
        s[10]=dynFM(2.0f*u[1],q[4]*q[15],s[10]);
        s[10]=dynFM(-2.0f*u[1],q[5]*q[14],s[10]);
        s[10]=dynFM(2.0f*u[1],q[6]*q[13],s[10]);
        s[10]=dynFM(-2.0f*u[1],q[7]*q[12],s[10]);
        s[11]=scalar*q[11];
        s[11]=dynFM(-2.0f*u[1],q[4]*q[14],s[11]);
        s[11]=dynFM(-2.0f*u[1],q[5]*q[15],s[11]);
        s[11]=dynFM(2.0f*u[1],q[6]*q[12],s[11]);
        s[11]=dynFM(2.0f*u[1],q[7]*q[13],s[11]);
        s[12]=scalar*q[12];
        s[12]=dynFM(-2.0f*u[1],q[2]*q[15],s[12]);
        s[12]=dynFM(2.0f*u[1],q[3]*q[14],s[12]);
        s[12]=dynFM(-2.0f*u[1],q[6]*q[11],s[12]);
        s[12]=dynFM(2.0f*u[1],q[7]*q[10],s[12]);
        s[13]=scalar*q[13];
        s[13]=dynFM(2.0f*u[1],q[2]*q[14],s[13]);
        s[13]=dynFM(2.0f*u[1],q[3]*q[15],s[13]);
        s[13]=dynFM(-2.0f*u[1],q[6]*q[10],s[13]);
        s[13]=dynFM(-2.0f*u[1],q[7]*q[11],s[13]);
        s[14]=scalar*q[14];
        s[14]=dynFM(-2.0f*u[1],q[2]*q[13],s[14]);
        s[14]=dynFM(-2.0f*u[1],q[3]*q[12],s[14]);
        s[14]=dynFM(2.0f*u[1],q[4]*q[11],s[14]);
        s[14]=dynFM(2.0f*u[1],q[5]*q[10],s[14]);
        s[15]=scalar*q[15];
        s[15]=dynFM(2.0f*u[1],q[2]*q[12],s[15]);
        s[15]=dynFM(-2.0f*u[1],q[3]*q[13],s[15]);
        s[15]=dynFM(-2.0f*u[1],q[4]*q[10],s[15]);
        s[15]=dynFM(2.0f*u[1],q[5]*q[11],s[15]);
        r[0]=dynFM(s[0],u[0],r[0]);
        r[0]=dynFM(s[1],u[1],r[0]);
        r[0]=dynFM(s[8],u[8],r[0]);
        r[0]=dynFM(s[9],u[9],r[0]);
        r[0]=dynFM(s[10],u[10],r[0]);
        r[1]=dynFM(s[1],u[0],r[1]);
        r[1]=dynFM(-s[0],u[1],r[1]);
        r[1]=dynFM(s[9],u[8],r[1]);
        r[1]=dynFM(-s[8],u[9],r[1]);
        r[1]=dynFM(-s[11],u[10],r[1]);
        r[2]=dynFM(s[2],u[0],r[2]);
        r[2]=dynFM(-s[3],u[1],r[2]);
        r[2]=dynFM(s[10],u[8],r[2]);
        r[2]=dynFM(s[11],u[9],r[2]);
        r[2]=dynFM(-s[8],u[10],r[2]);
        r[3]=dynFM(s[3],u[0],r[3]);
        r[3]=dynFM(s[2],u[1],r[3]);
        r[3]=dynFM(s[11],u[8],r[3]);
        r[3]=dynFM(-s[10],u[9],r[3]);
        r[3]=dynFM(s[9],u[10],r[3]);
        r[4]=dynFM(s[4],u[0],r[4]);
        r[4]=dynFM(-s[5],u[1],r[4]);
        r[4]=dynFM(s[12],u[8],r[4]);
        r[4]=dynFM(s[13],u[9],r[4]);
        r[4]=dynFM(s[14],u[10],r[4]);
        r[5]=dynFM(s[5],u[0],r[5]);
        r[5]=dynFM(s[4],u[1],r[5]);
        r[5]=dynFM(s[13],u[8],r[5]);
        r[5]=dynFM(-s[12],u[9],r[5]);
        r[5]=dynFM(s[15],u[10],r[5]);
        r[6]=dynFM(s[6],u[0],r[6]);
        r[6]=dynFM(s[7],u[1],r[6]);
        r[6]=dynFM(s[14],u[8],r[6]);
        r[6]=dynFM(-s[15],u[9],r[6]);
        r[6]=dynFM(-s[12],u[10],r[6]);
        r[7]=dynFM(s[7],u[0],r[7]);
        r[7]=dynFM(-s[6],u[1],r[7]);
        r[7]=dynFM(s[15],u[8],r[7]);
        r[7]=dynFM(s[14],u[9],r[7]);
        r[7]=dynFM(-s[13],u[10],r[7]);
        r[8]=dynFM(s[8],u[0],r[8]);
        r[8]=dynFM(-s[9],u[1],r[8]);
        r[8]=dynFM(-s[0],u[8],r[8]);
        r[8]=dynFM(s[1],u[9],r[8]);
        r[8]=dynFM(s[2],u[10],r[8]);
        r[9]=dynFM(s[9],u[0],r[9]);
        r[9]=dynFM(s[8],u[1],r[9]);
        r[9]=dynFM(-s[1],u[8],r[9]);
        r[9]=dynFM(-s[0],u[9],r[9]);
        r[9]=dynFM(-s[3],u[10],r[9]);
        r[10]=dynFM(s[10],u[0],r[10]);
        r[10]=dynFM(s[11],u[1],r[10]);
        r[10]=dynFM(-s[2],u[8],r[10]);
        r[10]=dynFM(s[3],u[9],r[10]);
        r[10]=dynFM(-s[0],u[10],r[10]);
        r[11]=dynFM(s[11],u[0],r[11]);
        r[11]=dynFM(-s[10],u[1],r[11]);
        r[11]=dynFM(-s[3],u[8],r[11]);
        r[11]=dynFM(-s[2],u[9],r[11]);
        r[11]=dynFM(s[1],u[10],r[11]);
        r[12]=dynFM(s[12],u[0],r[12]);
        r[12]=dynFM(s[13],u[1],r[12]);
        r[12]=dynFM(-s[4],u[8],r[12]);
        r[12]=dynFM(s[5],u[9],r[12]);
        r[12]=dynFM(s[6],u[10],r[12]);
        r[13]=dynFM(s[13],u[0],r[13]);
        r[13]=dynFM(-s[12],u[1],r[13]);
        r[13]=dynFM(-s[5],u[8],r[13]);
        r[13]=dynFM(-s[4],u[9],r[13]);
        r[13]=dynFM(s[7],u[10],r[13]);
        r[14]=dynFM(s[14],u[0],r[14]);
        r[14]=dynFM(-s[15],u[1],r[14]);
        r[14]=dynFM(-s[6],u[8],r[14]);
        r[14]=dynFM(-s[7],u[9],r[14]);
        r[14]=dynFM(-s[4],u[10],r[14]);
        r[15]=dynFM(s[15],u[0],r[15]);
        r[15]=dynFM(s[14],u[1],r[15]);
        r[15]=dynFM(-s[7],u[8],r[15]);
        r[15]=dynFM(s[6],u[9],r[15]);
        r[15]=dynFM(-s[5],u[10],r[15]);
        return r;
    }

    // Exact identity: (q*u)*q = 2*Re(q*u)*q - |q|^2*conj(u) - [u,q,q].
    // The integer-generated associator correction vanishes on alternative subalgebras.
    inline float16 dynBasis16(float16 q,float16 c,float16 u){
        float scalar=0.f,norm=0.f;
        scalar=dynFM(q[8],-u[8],scalar);
        scalar+=scalar;
        norm=dynFM(q[0],q[0],norm);
        norm=dynFM(q[1],q[1],norm);
        norm=dynFM(q[2],q[2],norm);
        norm=dynFM(q[3],q[3],norm);
        norm=dynFM(q[4],q[4],norm);
        norm=dynFM(q[5],q[5],norm);
        norm=dynFM(q[6],q[6],norm);
        norm=dynFM(q[7],q[7],norm);
        norm=dynFM(q[8],q[8],norm);
        norm=dynFM(q[9],q[9],norm);
        norm=dynFM(q[10],q[10],norm);
        norm=dynFM(q[11],q[11],norm);
        norm=dynFM(q[12],q[12],norm);
        norm=dynFM(q[13],q[13],norm);
        norm=dynFM(q[14],q[14],norm);
        norm=dynFM(q[15],q[15],norm);
        float16 s=(float16)(0.f),r=c;
        s[0]=scalar*q[0];
        s[1]=scalar*q[1];
        s[2]=scalar*q[2];
        s[3]=scalar*q[3];
        s[4]=scalar*q[4];
        s[5]=scalar*q[5];
        s[6]=scalar*q[6];
        s[7]=scalar*q[7];
        s[8]=dynFM(scalar,q[8],norm*u[8]);
        s[9]=scalar*q[9];
        s[10]=scalar*q[10];
        s[11]=scalar*q[11];
        s[12]=scalar*q[12];
        s[13]=scalar*q[13];
        s[14]=scalar*q[14];
        s[15]=scalar*q[15];
        r[0]=dynFM(s[8],u[8],r[0]);
        r[1]=dynFM(s[9],u[8],r[1]);
        r[2]=dynFM(s[10],u[8],r[2]);
        r[3]=dynFM(s[11],u[8],r[3]);
        r[4]=dynFM(s[12],u[8],r[4]);
        r[5]=dynFM(s[13],u[8],r[5]);
        r[6]=dynFM(s[14],u[8],r[6]);
        r[7]=dynFM(s[15],u[8],r[7]);
        r[8]=dynFM(-s[0],u[8],r[8]);
        r[9]=dynFM(-s[1],u[8],r[9]);
        r[10]=dynFM(-s[2],u[8],r[10]);
        r[11]=dynFM(-s[3],u[8],r[11]);
        r[12]=dynFM(-s[4],u[8],r[12]);
        r[13]=dynFM(-s[5],u[8],r[13]);
        r[14]=dynFM(-s[6],u[8],r[14]);
        r[15]=dynFM(-s[7],u[8],r[15]);
        return r;
    }

    // Exact identity: (q*u)*q = 2*Re(q*u)*q - |q|^2*conj(u) - [u,q,q].
    // The integer-generated associator correction vanishes on alternative subalgebras.
    inline float16 dynZero16(float16 q,float16 c,float16 u){
        float scalar=0.f,norm=0.f;
        scalar=dynFM(q[1],-u[1],scalar);
        scalar=dynFM(q[10],-u[10],scalar);
        scalar+=scalar;
        norm=dynFM(q[0],q[0],norm);
        norm=dynFM(q[1],q[1],norm);
        norm=dynFM(q[2],q[2],norm);
        norm=dynFM(q[3],q[3],norm);
        norm=dynFM(q[4],q[4],norm);
        norm=dynFM(q[5],q[5],norm);
        norm=dynFM(q[6],q[6],norm);
        norm=dynFM(q[7],q[7],norm);
        norm=dynFM(q[8],q[8],norm);
        norm=dynFM(q[9],q[9],norm);
        norm=dynFM(q[10],q[10],norm);
        norm=dynFM(q[11],q[11],norm);
        norm=dynFM(q[12],q[12],norm);
        norm=dynFM(q[13],q[13],norm);
        norm=dynFM(q[14],q[14],norm);
        norm=dynFM(q[15],q[15],norm);
        float16 s=(float16)(0.f),r=c;
        s[0]=scalar*q[0];
        s[1]=dynFM(scalar,q[1],norm*u[1]);
        s[1]=dynFM(2.0f*u[10],q[4]*q[15],s[1]);
        s[1]=dynFM(-2.0f*u[10],q[5]*q[14],s[1]);
        s[1]=dynFM(2.0f*u[10],q[6]*q[13],s[1]);
        s[1]=dynFM(-2.0f*u[10],q[7]*q[12],s[1]);
        s[2]=scalar*q[2];
        s[3]=scalar*q[3];
        s[3]=dynFM(-2.0f*u[10],q[4]*q[13],s[3]);
        s[3]=dynFM(2.0f*u[10],q[5]*q[12],s[3]);
        s[3]=dynFM(2.0f*u[10],q[6]*q[15],s[3]);
        s[3]=dynFM(-2.0f*u[10],q[7]*q[14],s[3]);
        s[4]=scalar*q[4];
        s[4]=dynFM(-2.0f*u[10],q[1]*q[15],s[4]);
        s[4]=dynFM(2.0f*u[10],q[3]*q[13],s[4]);
        s[4]=dynFM(-2.0f*u[10],q[5]*q[11],s[4]);
        s[4]=dynFM(2.0f*u[10],q[7]*q[9],s[4]);
        s[5]=scalar*q[5];
        s[5]=dynFM(2.0f*u[10],q[1]*q[14],s[5]);
        s[5]=dynFM(-2.0f*u[10],q[3]*q[12],s[5]);
        s[5]=dynFM(2.0f*u[10],q[4]*q[11],s[5]);
        s[5]=dynFM(-2.0f*u[10],q[6]*q[9],s[5]);
        s[6]=scalar*q[6];
        s[6]=dynFM(-2.0f*u[10],q[1]*q[13],s[6]);
        s[6]=dynFM(-2.0f*u[10],q[3]*q[15],s[6]);
        s[6]=dynFM(2.0f*u[10],q[5]*q[9],s[6]);
        s[6]=dynFM(2.0f*u[10],q[7]*q[11],s[6]);
        s[7]=scalar*q[7];
        s[7]=dynFM(2.0f*u[10],q[1]*q[12],s[7]);
        s[7]=dynFM(2.0f*u[10],q[3]*q[14],s[7]);
        s[7]=dynFM(-2.0f*u[10],q[4]*q[9],s[7]);
        s[7]=dynFM(-2.0f*u[10],q[6]*q[11],s[7]);
        s[8]=scalar*q[8];
        s[9]=scalar*q[9];
        s[10]=dynFM(scalar,q[10],norm*u[10]);
        s[10]=dynFM(2.0f*u[1],q[4]*q[15],s[10]);
        s[10]=dynFM(-2.0f*u[1],q[5]*q[14],s[10]);
        s[10]=dynFM(2.0f*u[1],q[6]*q[13],s[10]);
        s[10]=dynFM(-2.0f*u[1],q[7]*q[12],s[10]);
        s[11]=scalar*q[11];
        s[11]=dynFM(-2.0f*u[1],q[4]*q[14],s[11]);
        s[11]=dynFM(-2.0f*u[1],q[5]*q[15],s[11]);
        s[11]=dynFM(2.0f*u[1],q[6]*q[12],s[11]);
        s[11]=dynFM(2.0f*u[1],q[7]*q[13],s[11]);
        s[12]=scalar*q[12];
        s[12]=dynFM(-2.0f*u[1],q[2]*q[15],s[12]);
        s[12]=dynFM(2.0f*u[1],q[3]*q[14],s[12]);
        s[12]=dynFM(-2.0f*u[1],q[6]*q[11],s[12]);
        s[12]=dynFM(2.0f*u[1],q[7]*q[10],s[12]);
        s[13]=scalar*q[13];
        s[13]=dynFM(2.0f*u[1],q[2]*q[14],s[13]);
        s[13]=dynFM(2.0f*u[1],q[3]*q[15],s[13]);
        s[13]=dynFM(-2.0f*u[1],q[6]*q[10],s[13]);
        s[13]=dynFM(-2.0f*u[1],q[7]*q[11],s[13]);
        s[14]=scalar*q[14];
        s[14]=dynFM(-2.0f*u[1],q[2]*q[13],s[14]);
        s[14]=dynFM(-2.0f*u[1],q[3]*q[12],s[14]);
        s[14]=dynFM(2.0f*u[1],q[4]*q[11],s[14]);
        s[14]=dynFM(2.0f*u[1],q[5]*q[10],s[14]);
        s[15]=scalar*q[15];
        s[15]=dynFM(2.0f*u[1],q[2]*q[12],s[15]);
        s[15]=dynFM(-2.0f*u[1],q[3]*q[13],s[15]);
        s[15]=dynFM(-2.0f*u[1],q[4]*q[10],s[15]);
        s[15]=dynFM(2.0f*u[1],q[5]*q[11],s[15]);
        r[0]=dynFM(s[1],u[1],r[0]);
        r[0]=dynFM(s[10],u[10],r[0]);
        r[1]=dynFM(-s[0],u[1],r[1]);
        r[1]=dynFM(-s[11],u[10],r[1]);
        r[2]=dynFM(-s[3],u[1],r[2]);
        r[2]=dynFM(-s[8],u[10],r[2]);
        r[3]=dynFM(s[2],u[1],r[3]);
        r[3]=dynFM(s[9],u[10],r[3]);
        r[4]=dynFM(-s[5],u[1],r[4]);
        r[4]=dynFM(s[14],u[10],r[4]);
        r[5]=dynFM(s[4],u[1],r[5]);
        r[5]=dynFM(s[15],u[10],r[5]);
        r[6]=dynFM(s[7],u[1],r[6]);
        r[6]=dynFM(-s[12],u[10],r[6]);
        r[7]=dynFM(-s[6],u[1],r[7]);
        r[7]=dynFM(-s[13],u[10],r[7]);
        r[8]=dynFM(-s[9],u[1],r[8]);
        r[8]=dynFM(s[2],u[10],r[8]);
        r[9]=dynFM(s[8],u[1],r[9]);
        r[9]=dynFM(-s[3],u[10],r[9]);
        r[10]=dynFM(s[11],u[1],r[10]);
        r[10]=dynFM(-s[0],u[10],r[10]);
        r[11]=dynFM(-s[10],u[1],r[11]);
        r[11]=dynFM(s[1],u[10],r[11]);
        r[12]=dynFM(s[13],u[1],r[12]);
        r[12]=dynFM(s[6],u[10],r[12]);
        r[13]=dynFM(-s[12],u[1],r[13]);
        r[13]=dynFM(s[7],u[10],r[13]);
        r[14]=dynFM(-s[15],u[1],r[14]);
        r[14]=dynFM(-s[4],u[10],r[14]);
        r[15]=dynFM(s[14],u[1],r[15]);
        r[15]=dynFM(-s[5],u[10],r[15]);
        return r;
    }

    // Exact identity: (q*u)*q = 2*Re(q*u)*q - |q|^2*conj(u) - [u,q,q].
    // The integer-generated associator correction vanishes on alternative subalgebras.
    inline float16 dynNearZero16(float16 q,float16 c,float16 u){
        float scalar=0.f,norm=0.f;
        scalar=dynFM(q[0],u[0],scalar);
        scalar=dynFM(q[1],-u[1],scalar);
        scalar=dynFM(q[10],-u[10],scalar);
        scalar+=scalar;
        norm=dynFM(q[0],q[0],norm);
        norm=dynFM(q[1],q[1],norm);
        norm=dynFM(q[2],q[2],norm);
        norm=dynFM(q[3],q[3],norm);
        norm=dynFM(q[4],q[4],norm);
        norm=dynFM(q[5],q[5],norm);
        norm=dynFM(q[6],q[6],norm);
        norm=dynFM(q[7],q[7],norm);
        norm=dynFM(q[8],q[8],norm);
        norm=dynFM(q[9],q[9],norm);
        norm=dynFM(q[10],q[10],norm);
        norm=dynFM(q[11],q[11],norm);
        norm=dynFM(q[12],q[12],norm);
        norm=dynFM(q[13],q[13],norm);
        norm=dynFM(q[14],q[14],norm);
        norm=dynFM(q[15],q[15],norm);
        float16 s=(float16)(0.f),r=c;
        s[0]=dynFM(scalar,q[0],-norm*u[0]);
        s[1]=dynFM(scalar,q[1],norm*u[1]);
        s[1]=dynFM(2.0f*u[10],q[4]*q[15],s[1]);
        s[1]=dynFM(-2.0f*u[10],q[5]*q[14],s[1]);
        s[1]=dynFM(2.0f*u[10],q[6]*q[13],s[1]);
        s[1]=dynFM(-2.0f*u[10],q[7]*q[12],s[1]);
        s[2]=scalar*q[2];
        s[3]=scalar*q[3];
        s[3]=dynFM(-2.0f*u[10],q[4]*q[13],s[3]);
        s[3]=dynFM(2.0f*u[10],q[5]*q[12],s[3]);
        s[3]=dynFM(2.0f*u[10],q[6]*q[15],s[3]);
        s[3]=dynFM(-2.0f*u[10],q[7]*q[14],s[3]);
        s[4]=scalar*q[4];
        s[4]=dynFM(-2.0f*u[10],q[1]*q[15],s[4]);
        s[4]=dynFM(2.0f*u[10],q[3]*q[13],s[4]);
        s[4]=dynFM(-2.0f*u[10],q[5]*q[11],s[4]);
        s[4]=dynFM(2.0f*u[10],q[7]*q[9],s[4]);
        s[5]=scalar*q[5];
        s[5]=dynFM(2.0f*u[10],q[1]*q[14],s[5]);
        s[5]=dynFM(-2.0f*u[10],q[3]*q[12],s[5]);
        s[5]=dynFM(2.0f*u[10],q[4]*q[11],s[5]);
        s[5]=dynFM(-2.0f*u[10],q[6]*q[9],s[5]);
        s[6]=scalar*q[6];
        s[6]=dynFM(-2.0f*u[10],q[1]*q[13],s[6]);
        s[6]=dynFM(-2.0f*u[10],q[3]*q[15],s[6]);
        s[6]=dynFM(2.0f*u[10],q[5]*q[9],s[6]);
        s[6]=dynFM(2.0f*u[10],q[7]*q[11],s[6]);
        s[7]=scalar*q[7];
        s[7]=dynFM(2.0f*u[10],q[1]*q[12],s[7]);
        s[7]=dynFM(2.0f*u[10],q[3]*q[14],s[7]);
        s[7]=dynFM(-2.0f*u[10],q[4]*q[9],s[7]);
        s[7]=dynFM(-2.0f*u[10],q[6]*q[11],s[7]);
        s[8]=scalar*q[8];
        s[9]=scalar*q[9];
        s[10]=dynFM(scalar,q[10],norm*u[10]);
        s[10]=dynFM(2.0f*u[1],q[4]*q[15],s[10]);
        s[10]=dynFM(-2.0f*u[1],q[5]*q[14],s[10]);
        s[10]=dynFM(2.0f*u[1],q[6]*q[13],s[10]);
        s[10]=dynFM(-2.0f*u[1],q[7]*q[12],s[10]);
        s[11]=scalar*q[11];
        s[11]=dynFM(-2.0f*u[1],q[4]*q[14],s[11]);
        s[11]=dynFM(-2.0f*u[1],q[5]*q[15],s[11]);
        s[11]=dynFM(2.0f*u[1],q[6]*q[12],s[11]);
        s[11]=dynFM(2.0f*u[1],q[7]*q[13],s[11]);
        s[12]=scalar*q[12];
        s[12]=dynFM(-2.0f*u[1],q[2]*q[15],s[12]);
        s[12]=dynFM(2.0f*u[1],q[3]*q[14],s[12]);
        s[12]=dynFM(-2.0f*u[1],q[6]*q[11],s[12]);
        s[12]=dynFM(2.0f*u[1],q[7]*q[10],s[12]);
        s[13]=scalar*q[13];
        s[13]=dynFM(2.0f*u[1],q[2]*q[14],s[13]);
        s[13]=dynFM(2.0f*u[1],q[3]*q[15],s[13]);
        s[13]=dynFM(-2.0f*u[1],q[6]*q[10],s[13]);
        s[13]=dynFM(-2.0f*u[1],q[7]*q[11],s[13]);
        s[14]=scalar*q[14];
        s[14]=dynFM(-2.0f*u[1],q[2]*q[13],s[14]);
        s[14]=dynFM(-2.0f*u[1],q[3]*q[12],s[14]);
        s[14]=dynFM(2.0f*u[1],q[4]*q[11],s[14]);
        s[14]=dynFM(2.0f*u[1],q[5]*q[10],s[14]);
        s[15]=scalar*q[15];
        s[15]=dynFM(2.0f*u[1],q[2]*q[12],s[15]);
        s[15]=dynFM(-2.0f*u[1],q[3]*q[13],s[15]);
        s[15]=dynFM(-2.0f*u[1],q[4]*q[10],s[15]);
        s[15]=dynFM(2.0f*u[1],q[5]*q[11],s[15]);
        r[0]=dynFM(s[0],u[0],r[0]);
        r[0]=dynFM(s[1],u[1],r[0]);
        r[0]=dynFM(s[10],u[10],r[0]);
        r[1]=dynFM(s[1],u[0],r[1]);
        r[1]=dynFM(-s[0],u[1],r[1]);
        r[1]=dynFM(-s[11],u[10],r[1]);
        r[2]=dynFM(s[2],u[0],r[2]);
        r[2]=dynFM(-s[3],u[1],r[2]);
        r[2]=dynFM(-s[8],u[10],r[2]);
        r[3]=dynFM(s[3],u[0],r[3]);
        r[3]=dynFM(s[2],u[1],r[3]);
        r[3]=dynFM(s[9],u[10],r[3]);
        r[4]=dynFM(s[4],u[0],r[4]);
        r[4]=dynFM(-s[5],u[1],r[4]);
        r[4]=dynFM(s[14],u[10],r[4]);
        r[5]=dynFM(s[5],u[0],r[5]);
        r[5]=dynFM(s[4],u[1],r[5]);
        r[5]=dynFM(s[15],u[10],r[5]);
        r[6]=dynFM(s[6],u[0],r[6]);
        r[6]=dynFM(s[7],u[1],r[6]);
        r[6]=dynFM(-s[12],u[10],r[6]);
        r[7]=dynFM(s[7],u[0],r[7]);
        r[7]=dynFM(-s[6],u[1],r[7]);
        r[7]=dynFM(-s[13],u[10],r[7]);
        r[8]=dynFM(s[8],u[0],r[8]);
        r[8]=dynFM(-s[9],u[1],r[8]);
        r[8]=dynFM(s[2],u[10],r[8]);
        r[9]=dynFM(s[9],u[0],r[9]);
        r[9]=dynFM(s[8],u[1],r[9]);
        r[9]=dynFM(-s[3],u[10],r[9]);
        r[10]=dynFM(s[10],u[0],r[10]);
        r[10]=dynFM(s[11],u[1],r[10]);
        r[10]=dynFM(-s[0],u[10],r[10]);
        r[11]=dynFM(s[11],u[0],r[11]);
        r[11]=dynFM(-s[10],u[1],r[11]);
        r[11]=dynFM(s[1],u[10],r[11]);
        r[12]=dynFM(s[12],u[0],r[12]);
        r[12]=dynFM(s[13],u[1],r[12]);
        r[12]=dynFM(s[6],u[10],r[12]);
        r[13]=dynFM(s[13],u[0],r[13]);
        r[13]=dynFM(-s[12],u[1],r[13]);
        r[13]=dynFM(s[7],u[10],r[13]);
        r[14]=dynFM(s[14],u[0],r[14]);
        r[14]=dynFM(-s[15],u[1],r[14]);
        r[14]=dynFM(-s[4],u[10],r[14]);
        r[15]=dynFM(s[15],u[0],r[15]);
        r[15]=dynFM(s[14],u[1],r[15]);
        r[15]=dynFM(-s[5],u[10],r[15]);
        return r;
    }


inline DynamicsPlan pointDynamics(DynamicsPlan plan,float16 c,float16 q0){
    // A conservative safeguard for restored/frozen points: never truncate a
    // component because an old pool extends outside the new sampling plane.
    for(int i=0;i<16;++i)if(!(plan.supportMask&(1u<<i)) && (c[i]!=0.f || q0[i]!=0.f)){
        plan.dimension=16;plan.supportMask=0xffffu;plan.lowerGrowth=plan.fullLowerGrowth;plan.family=0;
        if(plan.kind!=0)plan.kind=1;
        break;
    }
    return plan;
}
inline float16 orbitStepPacked(float16 q,float16 c,DynamicsPlan p){
    if(p.kind==0)return dynSquare(q,c);
    if(p.kind==2){
        float16 r=(float16)(0.f);r[0]=c[0];r[1]=c[1];
        r[0]=dynFM(p.tensorScale,q[0]*q[0],r[0]);
        r[0]=dynFM(-p.tensorScale,q[1]*q[1],r[0]);
        r[1]=dynFM(2.f*p.tensorScale,q[0]*q[1],r[1]);
        return r;
    }
    if(p.dimension==2)return dynCanonical2(q,c,p.u);
    if(p.dimension==4)return dynCanonical4(q,c,p.u);
    if(p.dimension==8)return dynCanonical8(q,c,p.u);
    if(p.family==1)return dynBasis16(q,c,p.u);
    if(p.family==2)return dynZero16(q,c,p.u);
    if(p.family==3)return dynNearZero16(q,c,p.u);
    return dynCanonical16(q,c,p.u);
}
inline bool dynInsideCritical(float16 c,float16 q0){
    if(dynNorm2(q0)!=0.f)return false;
    float im=0.f;for(int i=1;i<16;++i)im=dynFM(c[i],c[i],im);
    const float a=c[0]-.25f,r=dynFM(a,a,im),b=c[0]+1.f;
    return r*(r+a)<=.25f*im || dynFM(b,b,im)<=.0625f;
}
inline float dynRadius2(float16 c,float configured,DynamicsPlan plan){
    if(!(plan.lowerGrowth>0.f))return 3.402823466e38f;
    const float C=sqrt(dynNorm2(c)),m=plan.lowerGrowth;
    float radius=(1.f+sqrt(1.f+4.f*m*C))/(2.f*m);
    radius*=1.00000762939453125f; // outward margin for FP32 evaluation
    return fmax(configured,radius*radius);
}
inline float dynPotential(float16 q,float16 c,unsigned N,int limit){
    const float C=sqrt(dynNorm2(c));float value=((float)(N));
    for(int k=0;k<20;++k){
        const float n=dynNorm2(q);if(!(n>0.f)||!dynFinite(n))break;
        const float logR=.5f*log(n);if(!(logR>0.f))break;
        value=((float)(N))-log2(logR);
        const float delta=fmin(.25f,C/n);
        const float low=logR+log1p(-delta),high=logR+log1p(delta);
        if(low>0.f&&high>0.f){
            const float lo=((float)(N))-log2(high),hi=((float)(N))-log2(low);
            value=.5f*(lo+hi);if(hi-lo<.002f)break;
        }
        if(n>1.e30f)break;
        q=dynSquare(q,c);++N;
    }
    if(!dynFinite(value))value=((float)(N));
    return fmin(((float)(limit+32)),fmax(0.f,value));
}
inline bool dynSamePoint(float16 a,float16 b){return all(as_uint16(a)==as_uint16(b));}
inline uint dynCyclePrefix(float16 q0,float16 c,DynamicsPlan plan,uint period,uint budget){
    if(!period||period>budget)return 0u;
    float16 a=q0,b=q0;
    for(uint j=0;j<period;++j)b=orbitStepPacked(b,c,plan);
    uint start=0;
    while(!dynSamePoint(a,b)&&start<budget){a=orbitStepPacked(a,c,plan);b=orbitStepPacked(b,c,plan);++start;}
    if(start==budget||period>budget-start)return 0u;
    return start?start+period-1u:period;
}
inline Seed classifySeed(float16 point,float weight,float16 q0,DynamicsPlan original,float bailout2,int limit,int minimum){
    Seed out=(Seed){0};for(int i=0;i<16;++i)out.point[i]=point[i];out.weight=weight;
    const DynamicsPlan plan=pointDynamics(original,point,q0);
    if(plan.dimension!=original.dimension)out.flags|=SeedPlanFallback;
    const bool square=plan.kind==0;
    if(square && dynInsideCritical(point,q0)){out.flags|=SeedInteriorShortcut;return out;}
    const float radius2=dynRadius2(point,bailout2,plan);
    float16 q=q0,cycleAnchor=q0;uint cyclePower=1u,cycleLength=0u;
    bool outside=dynNorm2(q0)>bailout2;
    if(outside)out.flags|=SeedExcursion;
    const int budget=limit>0?limit:0;
    for(int k=0;k<budget;++k){
        const float before=dynNorm2(q);
        // This is a numerical stop, never an escape claim. It also prevents
        // the cubic intermediate from overflowing along an annihilator.
        if(!dynFinite(before)||before>1.e30f){out.flags|=SeedNumericalLimit;out.escape=square?0u:((uint)(k));return out;}
        const float16 next=orbitStepPacked(q,point,plan);
        const float norm=dynNorm2(next);
        if(!dynFinite(norm)){out.flags|=SeedNumericalLimit;out.escape=square?0u:((uint)(k));return out;}
        q=next;
        if(norm>bailout2){out.flags|=SeedExcursion;outside=true;}
        else if(outside){out.flags|=SeedReturned;outside=false;}
        if(plan.lowerGrowth>0.f && norm>radius2){
            out.flags|=SeedBoundCrossed;
            if(k+1>=(square?minimum:2))out.escape=((uint)(k));
            if(square)out.logPotential=dynPotential(q,point,((uint)(k+1)),budget);
            return out;
        }
        if(!square){
            ++cycleLength;
            if(dynSamePoint(q,cycleAnchor)){
                const uint prefix=dynCyclePrefix(q0,point,plan,cycleLength,(uint)budget);
                if(prefix){out.flags|=SeedCycleClosed;out.escape=prefix;return out;}
            }
            if(cycleLength==cyclePower){
                cycleAnchor=q;cycleLength=0u;
                cyclePower=cyclePower>(uint)budget/2u?(uint)budget:cyclePower*2u;
            }
        }
    }
    out.flags|=SeedIterationLimit;
    // Twisted maps are finite-horizon observations, including large excursions
    // and returns. No square-map potential is assigned to them.
    if(!square)out.escape=((uint)(budget));
    return out;
}

ulong mix64(ulong x) {
    x+=(ulong)0x9e3779b97f4a7c15UL;
    x=(x^(x>>30))*(ulong)0xbf58476d1ce4e5b9UL;
    x=(x^(x>>27))*(ulong)0x94d049bb133111ebUL;
    return x^(x>>31);
}
float rnd(ulong x){return convert_float(mix64(x)>>40)*(1.0f/16777216.0f);}
float16 seedParameter(const Seed* seed){
    float16 point;
    for(int i=0;i<16;++i)point[i]=seed->point[i];
    return point;
}
float dot16(float16 a,float16 b){
    return dot(a.s0123,b.s0123)+dot(a.s4567,b.s4567)+dot(a.s89ab,b.s89ab)+dot(a.scdef,b.scdef);
}
__kernel void generate_adaptive(__global const float4* atlas,uint cells,int disk,ulong first,
       __global Seed* out,__global volatile uint* counts,__global volatile uint* sums,uint trials,int maxIter,int minimum,
       float16 c0,float16 e1,float16 e2,float16 q0,float16 unit,int dynKernel,int dynDimension,int dynFamily,uint dynMask,float dynGrowth,float dynFullGrowth,float dynTensorScale,float bailout2,
       float16 f1,float16 f2,float16 f3,float16 f4,float centerU,float centerV,float span,
       float depth,float depth4,float sigma,float thickness,int depthMode,int slabMode,int width,int height){
    uint lane=get_global_id(0);if(lane>=trials)return;
    ulong trial=first+lane;

    unsigned lo=0,hi=cells-1;
    const float selector=rnd(4*trial);
    while(lo<hi){
        unsigned mid=lo+(hi-lo)/2;
        if(disk==4 ? atlas[mid].w<=selector : atlas[mid].w<selector)lo=mid+1;else hi=mid;
    }
    const float4 cell=atlas[lo];
    const float x=cell.x+cell.z*rnd(4*trial+1),y=cell.y+cell.z*rnd(4*trial+2);
    float u=-2.f+3.f*x,v=-1.5f+3.f*y;
    if(disk==3){
        const float4 next=atlas[(lo+1)%cells];
        const float radius=sqrt(rnd(4*trial+1)),t=rnd(4*trial+2);
        u=radius*((1.f-t)*cell.x+t*next.x);v=radius*((1.f-t)*cell.y+t*next.y);
    }else if(disk==4){u=x-.5f;v=y-.5f;}else if(disk){
        const float sx=2.f*x-1.f,sy=2.f*y-1.f;
        float radius=0.f,angle=0.f;
        if(fabs(sx)>fabs(sy)){radius=sx;angle=.7853981634f*(sy/sx);}
        else if(sy!=0.f){radius=sy;angle=1.5707963268f-.7853981634f*(sx/sy);}
        const float scale=disk==2?2.f:1.692568751f,center=disk==2?0.f:-.5f;
        u=center+scale*radius*cos(angle);v=scale*radius*sin(angle);
    }
    float16 cc=c0+e1*u+e2*v;
    DynamicsPlan plan=makeDynamics(unit,dynKernel,dynDimension,dynFamily,dynMask,dynGrowth,dynFullGrowth,dynTensorScale);
    Seed seed=classifySeed(cc,1.f,q0,plan,bailout2,maxIter,minimum);
    out[lane]=seed;
    atomic_inc(counts);
    if(disk>=3 || seed.escape==0)return;
    atomic_inc(counts+1+lo);
    atomic_add(sums+lo,(uint)(4096.f*fmin(1.f,seed.escape/140.f)));

}
__kernel void reclassify_candidates(__global Seed* out,__global const Seed* input,uint count,int maxIter,int minimum,
    float16 c0,float16 e1,float16 e2,float16 q0,float16 unit,int dynKernel,int dynDimension,int dynFamily,uint dynMask,float dynGrowth,float dynFullGrowth,float dynTensorScale,float bailout2){
    uint id=get_global_id(0);if(id>=count)return;
    Seed source=input[id];float16 c=seedParameter(&source);
    DynamicsPlan plan=makeDynamics(unit,dynKernel,dynDimension,dynFamily,dynMask,dynGrowth,dynFullGrowth,dynTensorScale);
    out[id]=classifySeed(c,source.weight,q0,plan,bailout2,maxIter,minimum);
}
__kernel void probe_visibility(__global const Seed* seeds,uint count,uint samples,__global volatile uint* hits,
        float16 c0,float16 e1,float16 e2,float16 q0,float16 unit,int dynKernel,int dynDimension,int dynFamily,uint dynMask,float dynGrowth,float dynFullGrowth,float dynTensorScale,float16 f1,float16 f2,float16 f3,float16 f4,
        float centerU,float centerV,float span,float depth,float depth4,float sigma,int depthMode,int slabMode,float thickness,int width,int height,
        int classificationLimit,int minimum,float bailout2){
    uint j=get_global_id(0);if(j>=samples)return;
    Seed s=seeds[((2ul*j+1)*count)/(2ul*samples)];
    float16 q=q0,cc=seedParameter(&s);
    DynamicsPlan plan=makeDynamics(unit,dynKernel,dynDimension,dynFamily,dynMask,dynGrowth,dynFullGrowth,dynTensorScale);
    if(classificationLimit)s=classifySeed(cc,s.weight,q0,plan,bailout2,classificationLimit,minimum);
    if(!s.escape)return;
    plan=pointDynamics(plan,cc,q0);
    bool visible=false;
    for(unsigned k=0;k<s.escape && !visible;++k){
        q=orbitStepPacked(q,cc,plan);
        if(classificationLimit&&k==0)continue;
        if(!visible){
            const float sx=(dot16(q,f1)-centerU)/span*min(width,height)/width+.5f,sy=(dot16(q,f2)-centerV)/span*min(width,height)/height+.5f;
            visible=(sx>=0.f && sx<1.f && sy>=0.f && sy<1.f &&
                (depthMode==2 || fabs(dot16(q,f3)-depth)<=sigma*(depthMode==1?3.f:1.f)) &&
                (slabMode==0 || fabs(dot16(q,f4)-depth4)<=thickness*(slabMode==2?3.f:1.f)));
        }
    }
    if(visible)atomic_inc(hits);
}
inline uint orbitColorCode(uint encodedPotential,uint iteration,int square){
    return square?encodedPotential:(iteration<4096u?iteration*16u:65535u);
}
__kernel void replay(__global const Seed* seeds,uint first,uint count,__global volatile ulong* hist,
    float16 c0,float16 e1,float16 e2,float16 q0,float16 unit,int dynKernel,int dynDimension,int dynFamily,uint dynMask,float dynGrowth,float dynFullGrowth,float dynTensorScale,
    float16 f1,float16 f2,float16 f3,float16 f4,
    float centerU,float centerV,float span,float depth,float depth4,float sigma,
    int depthMode,int slabMode,float thickness,int width,int height,int classificationLimit,int minimum,float bailout2){
    uint lane=get_global_id(0);
    if(lane>=count)return;
    uint id=first+lane;
    Seed s=seeds[id];
    float16 cc=seedParameter(&s);
    float16 q=q0;
    DynamicsPlan plan=makeDynamics(unit,dynKernel,dynDimension,dynFamily,dynMask,dynGrowth,dynFullGrowth,dynTensorScale);
    if(classificationLimit)s=classifySeed(cc,s.weight,q0,plan,bailout2,classificationLimit,minimum);
    if(!s.escape)return;
    plan=pointDynamics(plan,cc,q0);
    const int square=plan.kind==0;
    const uint potential=square?(uint)clamp(floor(16.0f*fmax(0.0f,s.logPotential)+.5f),0.0f,65535.0f):0u;
    const int countPixels=width*height;
    ulong salt=s.escape;
    for(int i=0;i<16;i+=2)salt=mix64(salt^((ulong)as_uint(s.point[i])<<32)^as_uint(s.point[i+1]));
    float inv=min(width,height)/span;
    float invSigma=1.0f/sigma,invThickness=1.0f/thickness;
    for(uint n=0;n<s.escape;++n){
        q=orbitStepPacked(q,cc,plan);
        float u=dot16(q,f1),v=dot16(q,f2);
        float sx=(u-centerU)*inv+width*.5f,sy=(v-centerV)*inv+height*.5f;
        if(!(sx>=0.f && sx<width && sy>=0.f && sy<height))continue;
        int px=(int)sx,py=(int)sy;
        float d=dot16(q,f3)-depth;
        float weight=1.0f;
        if(depthMode==0){if(fabs(d)>sigma)continue;}
        else if(depthMode==1){if(fabs(d)>3.0f*sigma)continue;
              float x=d*invSigma;weight=native_exp(-.5f*x*x);}
        if(slabMode){
            float h=dot16(q,f4)-depth4;
            if(slabMode==1){if(fabs(h)>thickness)continue;}
            else {if(fabs(h)>3.0f*thickness)continue;
                  float x=h*invThickness;weight*=native_exp(-.5f*x*x);}
        }
        float exact=4096.0f*weight*s.weight;
        ulong amount=(ulong)floor(exact);
        ulong hash=mix64(salt^n) ^ ((ulong)(uint)px<<32) ^ (uint)py;
        float frac=exact-(float)amount;
        if(rnd(hash)<frac) ++amount;
        if(amount){
            uint pixel=(uint)(py*width+px);
            uint pc=orbitColorCode(potential,n+1u,square);
            float exactInverse=convert_float(amount)/convert_float(n+1u);
            ulong inverse=(ulong)floor(exactInverse);
            if(rnd(hash ^ (ulong)0x4d3c2b1a99ef0071UL)<exactInverse-convert_float(inverse))++inverse;
            atom_add(&hist[pixel],amount);
            atom_add(&hist[countPixels+pixel],inverse);
            atom_add(&hist[2*countPixels+pixel],amount*(ulong)pc);
            atom_add(&hist[3*countPixels+pixel],inverse*(ulong)pc);
            atom_add(&hist[4*countPixels+pixel],amount*(ulong)pc*(ulong)pc/16ul);
        }
    }
}
typedef struct {
    float exposure,contrast,time,octave,visitScale;
    int measure,axis,mode,gate,classicTone;
    float stops[5][3];
    float measureParams[4];
    float axisWeights[5];
} ColorSettings;
typedef struct {float low,span,white;unsigned occupied;} ColorRanges;
typedef struct {float density,coordinate,potential,spread;} ColorSample;
inline ColorSample colorSample(float visits,float inverse,float potentialSum,float earlySum,float squareSum,ColorSettings opt){
    ColorSample s={0,0,0,0};
    if(visits<=0.f)return s;
    const float base=(1.f-opt.time)*visits+opt.time*inverse;
    const float mass=((1.f-opt.time)*potentialSum+opt.time*earlySum)/16.f;
    const float mean=potentialSum/(16.f*visits);
    const float early=inverse>0.f?earlySum/(16.f*inverse):mean;
    const float variance=fmax(0.f,squareSum/(16.f*visits)-mean*mean);
    const float deviation=sqrt(variance);
    s.potential=base>0.f?mass/base:mean;
    s.spread=deviation/(1.f+mean+deviation);
    switch(opt.measure){
        case 1:s.density=inverse;break;
        case 2:s.density=fmax(0.f,visits-inverse);break;
        case 3:s.density=mass;break;
        case 4:s.density=visits*s.spread;break;
        case 5:s.density=visits*(1.f-s.spread);break;
        case 6:s.density=squareSum/16.f;break;
        case 7:s.density=visits/(1.f+mean);break;
        case 8:s.density=4096.f*mean;break;
        case 9:s.density=4096.f*sqrt(fmax(0.f,squareSum/(16.f*visits)));break;
        case 10:s.density=4096.f*deviation;break;
        case 11:s.density=4096.f*fmin(1.f,fmax(0.f,inverse/visits));break;
        case 12:{
            // Normalize visit mass before taking powers, matching CPU/CUDA.
            if(base<=0.f)break;
            const float d=fmax(1.e-30f,base*opt.visitScale/4096.f);
            const float earlyFraction=fmin(1.f,fmax(1.f/4096.f,inverse/visits));
            const float logDensity=opt.measureParams[0]*log2(d)
                +opt.measureParams[1]*log2(1.f+s.potential)
                +opt.measureParams[2]*log2(earlyFraction)
                +opt.measureParams[3]*s.spread;
            s.density=4096.f*exp2(fmin(40.f,fmax(-40.f,logDensity)));
            break;
        }
        default:s.density=base;break;
    }
    // Keep intensive statistics independent of the accumulating visit mass.
    if(opt.measure<8 || opt.measure>12)s.density*=opt.visitScale;
    switch(opt.axis){
        case 1:s.coordinate=log1p(s.potential)/8.31776617f;break;
        case 2:s.coordinate=log1p(96.f*inverse/visits)/4.57471098f;break;
        case 3:s.coordinate=s.spread;break;
        case 4:s.coordinate=.5f+.5f*(early-mean)/(1.f+mean+early);break;
        case 5:{
            const float descriptors[5]={log2(1.f+s.density)/48.f,
                log1p(s.potential)/8.31776617f,
                log1p(96.f*inverse/visits)/4.57471098f,s.spread,
                .5f+.5f*(early-mean)/(1.f+mean+early)};
            s.coordinate=.5f;
            for(int k=0;k<5;++k)
                s.coordinate+=opt.axisWeights[k]*(fmin(1.f,fmax(0.f,descriptors[k]))-.5f);
            break;
        }
        default:s.coordinate=log2(1.f+s.density)/48.f;break;
    }
    s.coordinate=fmin(1.f,fmax(0.f,s.coordinate));
    return s;
}
inline unsigned shadePixel(ColorSample s,ColorSettings opt,ColorRanges ranges,float gradient){
    if(s.density<=0.f)return 0xff000000u;
    const float x=fmin(1.f,s.density/ranges.white);
    float value=opt.exposure*(opt.classicTone
        ? asinh(3.f*x)/1.81844646f
        : pow(log1p(60.f*x)/4.11087386f,.82f));
    if(opt.mode==2 || opt.mode==4)value*=1.f+opt.contrast*gradient;
    if(opt.mode==3 || opt.mode==4)value*=1.f+.35f*opt.contrast*s.spread;
    if(opt.gate){
        const float z=(log1p(s.potential)/8.31776617f-opt.octave)/.18f;
        value*=.22f+.78f*exp(-.5f*z*z);
    }
    const float t=fmin(1.f,fmax(0.f,.5f+opt.contrast*((s.coordinate-ranges.low)/ranges.span-.5f)));
    const float pos=4.f*t;
    const int k=(int)fmin(3.f,pos);
    const float w=pos-k;
    float rgb[3];
    for(int c=0;c<3;++c)rgb[c]=(1.f-w)*opt.stops[k][c]+w*opt.stops[k+1][c];
    const float gray=.2126f*rgb[0]+.7152f*rgb[1]+.0722f*rgb[2];
    unsigned pixel=0xff000000u;
    for(int c=0;c<3;++c){
        const float color=opt.mode==0?1.f:gray+fmin(1.f,opt.contrast)*(rgb[c]-gray);
        const float channel=fmin(1.f,fmax(0.f,value*color));
        unsigned code=(unsigned)(255.f*channel+.5f);
        if(opt.classicTone && channel>0.f && code==0)code=1;
        pixel|=code<<(16-8*c);
    }
    return pixel;
}
inline float slopeRelief(float left,float right,float up,float down,float density,float white){
    const float slope=-.0225f*(right-left)-.015f*(down-up);
    return fmin(.35f,fmax(-.35f,slope))*fmin(1.f,density/(white*.004f+1.f));
}

inline ColorSample readColor(__global const ulong* h,unsigned i,ColorSettings opt,int countPixels){
    return colorSample((float)h[i],(float)h[countPixels+i],(float)h[2*countPixels+i],(float)h[3*countPixels+i],(float)h[4*countPixels+i],opt);
}
__kernel void visit_totals(__global const ulong* h,__global volatile ulong* totals,int countPixels){
    __local ulong mass[256],peak[256];
    __local uint occupied[256];
    const uint lane=get_local_id(0);
    ulong m=0,p=0;uint n=0;
    for(uint i=get_global_id(0);i<countPixels;i+=get_global_size(0)){
        const ulong visits=h[i];m+=visits;p=max(p,visits);n+=(visits!=0);
    }
    mass[lane]=m;peak[lane]=p;occupied[lane]=n;
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint stride=128;stride;stride>>=1){
        if(lane<stride){
            mass[lane]+=mass[lane+stride];occupied[lane]+=occupied[lane+stride];
            if(peak[lane+stride]>peak[lane])peak[lane]=peak[lane+stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if(lane==0){
        atom_add(totals,mass[0]);atom_add(totals+1,(ulong)occupied[0]);
        // OpenCL 1.2 devices may expose base 64-bit atomics without atom_max.
        ulong old=atom_add(totals+2,(ulong)0);
        while(old<peak[0]){
            const ulong observed=atom_cmpxchg(totals+2,old,peak[0]);
            if(observed==old)break;
            old=observed;
        }
    }
}
inline float visitScale(__global const ulong* totals){
    ulong m=totals[0],n=totals[1];
    if(n>1){m-=totals[2];--n;}
    return m?4096.f*convert_float(n)/convert_float(m):1.f;
}
__kernel void color_stats(__global const ulong* h,__global const ulong* totals,__global volatile uint* bins,ColorSettings opt,int countPixels){
    opt.visitScale=visitScale(totals);
    __local unsigned localBins[257];
    unsigned lid=get_local_id(0),i=get_global_id(0);
    localBins[lid]=0;
    if(lid==0)localBins[256]=0;
    barrier(CLK_LOCAL_MEM_FENCE);
    if(i<countPixels && h[i]){
        atomic_inc(localBins+256);
        ColorSample s=readColor(h,i,opt,countPixels);
        if(s.density>0){
            atomic_inc(localBins+min(127,(int)(s.coordinate*128.f)));
            atomic_inc(localBins+128+min(127,(int)(2.f*log2(fmax(1.f,s.density)))));
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if(localBins[lid])atomic_add(bins+lid,localBins[lid]);
    if(lid==0 && localBins[256])atomic_add(bins+256,localBins[256]);
}
__kernel void color_frame(__global const ulong* h,__global const ulong* totals,__global uint* out,ColorSettings opt,ColorRanges ranges,int width,int height){
    const int countPixels=width*height;
    opt.visitScale=visitScale(totals);
    unsigned i=get_global_id(0);if(i>=countPixels)return;
    ColorSample s=readColor(h,i,opt,countPixels);float grad=0.f;
    if((opt.mode==2||opt.mode==4) && i>=width && i<countPixels-width && i%width>0 && i%width<width-1 &&
       h[i-1] && h[i+1] && h[i-width] && h[i+width]){
        grad=slopeRelief(readColor(h,i-1,opt,countPixels).potential,readColor(h,i+1,opt,countPixels).potential,
                         readColor(h,i-width,opt,countPixels).potential,readColor(h,i+width,opt,countPixels).potential,s.density,ranges.white);
    }
    out[i]=shadePixel(s,opt,ranges,grad);
}
)CLC";
class OpenCLBackend final:public OrbitBackend {
    cl_context ctx=nullptr;
    cl_command_queue gen=nullptr,draw=nullptr;
    cl_program prog=nullptr;
    cl_kernel make=nullptr,reclass=nullptr,test=nullptr,paint=nullptr,visitTotals=nullptr,stats=nullptr,colorFrame=nullptr;
    cl_mem atlas=nullptr,counts=nullptr,sums=nullptr,hist=nullptr,totals=nullptr,bins=nullptr,pixels=nullptr,displayProbeHits=nullptr;
    AtlasFeedback feedback;
    size_t atlasCapacity=8192;
    std::string deviceName;
    uint64_t limit=0;
    static void ck(cl_int e,const char* op){if(e!=CL_SUCCESS)throw std::runtime_error(std::string(op)+" OpenCL "+std::to_string(e));}
    template<class T>static void arg(cl_kernel k,cl_uint& i,const T& value){ck(clSetKernelArg(k,i++,sizeof(T),&value),"kernel argument");}
    static cl_float16 vec(const Sedenion& q){
        cl_float16 r{};std::copy_n(q.v,dimension,r.s);return r;
    }
    static void axes(cl_kernel k,cl_uint& i,const Frame& f,const Reproject& r){for(Sedenion q:{f.axes[0],f.axes[1],f.axes[r.normal(0)],f.axes[r.normal(1)]})arg(k,i,vec(q));}
    static void geometry(cl_kernel k,cl_uint& i,const Frame& f){
        for(Sedenion q:{f.c0,f.e1,f.e2,f.q0})arg(k,i,vec(q));
        cl_float16 u{};std::copy_n(f.dynamics.u.v,16,u.s);arg(k,i,u);
        arg(k,i,cl_int(f.dynamics.kernel));arg(k,i,cl_int(f.dynamics.dimension));arg(k,i,cl_int(f.dynamics.family));arg(k,i,cl_uint(f.dynamics.supportMask));
        arg(k,i,cl_float(f.dynamics.lowerGrowth));arg(k,i,cl_float(f.dynamics.fullLowerGrowth));arg(k,i,cl_float(f.dynamics.tensorScale));
    }
    static void camera(cl_kernel k,cl_uint& i,const Reproject& r){
        for(double v:{r.view.centerU,r.view.centerV,r.view.span,r.depth(0),r.depth(1),r.sigma})arg(k,i,cl_float(v));
    }
    static void read(cl_command_queue q,cl_mem b,size_t offset,size_t bytes,void* out){
        ck(clEnqueueReadBuffer(q,b,CL_TRUE,offset,bytes,out,0,nullptr,nullptr),"buffer read");
    }
    static void zero(cl_command_queue q,cl_mem b,size_t bytes){
        cl_uint v=0;ck(clEnqueueFillBuffer(q,b,&v,sizeof(v),0,bytes,0,nullptr,nullptr),"clear buffer");
    }
    static void launch(cl_command_queue q,cl_kernel k,unsigned n,bool local=false){
        const size_t group=256,size=((size_t(n)+255)/256)*256;
        ck(clEnqueueNDRangeKernel(q,k,1,nullptr,&size,local?&group:nullptr,0,nullptr,nullptr),"kernel launch");
    }
    cl_mem alloc(size_t bytes){
        cl_int e;auto m=clCreateBuffer(ctx,CL_MEM_READ_WRITE,bytes,nullptr,&e);ck(e,"buffer allocation");return m;
    }
    void release(){
        for(auto b:{atlas,counts,sums,hist,totals,bins,pixels,displayProbeHits})if(b)clReleaseMemObject(b);
        for(auto k:{make,reclass,test,paint,visitTotals,stats,colorFrame})if(k)clReleaseKernel(k);
        if(prog)clReleaseProgram(prog);
        if(draw)clReleaseCommandQueue(draw);
        if(gen)clReleaseCommandQueue(gen);
        if(ctx)clReleaseContext(ctx);
    }
public:
    explicit OpenCLBackend(const std::string& vendor){
        try{
            cl_uint nplat=0;ck(clGetPlatformIDs(0,nullptr,&nplat),"platform count");
            std::vector<cl_platform_id> plats(nplat);
            ck(clGetPlatformIDs(nplat,plats.data(),nullptr),"platform list");
            cl_device_id best=nullptr;
            // Prefer discrete NVIDIA for 'any'; allow explicit Intel selection.
            int bestScore=-1;
            for(auto p:plats){
                cl_uint n=0;
                if(clGetDeviceIDs(p,CL_DEVICE_TYPE_GPU,0,nullptr,&n)!=CL_SUCCESS||!n)continue;
                std::vector<cl_device_id> devs(n);
                ck(clGetDeviceIDs(p,CL_DEVICE_TYPE_GPU,n,devs.data(),nullptr),"devices");
                for(auto d:devs){
                    cl_uint id=0;clGetDeviceInfo(d,CL_DEVICE_VENDOR_ID,sizeof(id),&id,nullptr);
                    if(vendor=="intel"&&id!=0x8086)continue;
                    if(vendor=="nvidia"&&id!=0x10de)continue;
                    if(vendor=="amd"&&id!=0x1002)continue;
                    int score=(id==0x10de)?3:((id==0x1002)?2:1);
                    if(score>bestScore){bestScore=score;best=d;}
                }
            }
            if(!best)throw std::runtime_error("Requested OpenCL GPU not available");
            size_t extLen=0;clGetDeviceInfo(best,CL_DEVICE_EXTENSIONS,0,nullptr,&extLen);
            std::string extensions(extLen,'\0');
            clGetDeviceInfo(best,CL_DEVICE_EXTENSIONS,extLen,extensions.data(),nullptr);
            if(extensions.find("cl_khr_int64_base_atomics")==std::string::npos)
                throw std::runtime_error("OpenCL GPU lacks 64-bit integer atomics; use --cpu");
            cl_ulong bytes=0;ck(clGetDeviceInfo(best,CL_DEVICE_GLOBAL_MEM_SIZE,sizeof(bytes),&bytes,nullptr),"GPU memory");limit=bytes/4;
            char name[256]{};clGetDeviceInfo(best,CL_DEVICE_NAME,sizeof(name),name,nullptr);deviceName="OpenCL "+std::string(name);
            cl_int e;ctx=clCreateContext(nullptr,1,&best,nullptr,nullptr,&e);ck(e,"context");
            gen=clCreateCommandQueue(ctx,best,0,&e);ck(e,"generation queue");
            draw=clCreateCommandQueue(ctx,best,0,&e);ck(e,"display queue");
            prog=clCreateProgramWithSource(ctx,1,&OPENCL_SOURCE,nullptr,&e);ck(e,"program");
            if(clBuildProgram(prog,1,&best,"-cl-std=CL1.2",nullptr,nullptr)!=CL_SUCCESS){
                size_t n=0;clGetProgramBuildInfo(prog,best,CL_PROGRAM_BUILD_LOG,0,nullptr,&n);
                std::string msg(n,' ');clGetProgramBuildInfo(prog,best,CL_PROGRAM_BUILD_LOG,n,msg.data(),nullptr);
                throw std::runtime_error("OpenCL kernels: "+msg);
            }
            auto kernel=[&](const char* s){auto k=clCreateKernel(prog,s,&e);ck(e,s);return k;};
            make=kernel("generate_adaptive");reclass=kernel("reclassify_candidates");test=kernel("probe_visibility");paint=kernel("replay");visitTotals=kernel("visit_totals");stats=kernel("color_stats");colorFrame=kernel("color_frame");
            atlas=alloc(atlasCapacity*sizeof(cl_float4));counts=alloc(8193*4);sums=alloc(8192*4);
            totals=alloc(3*sizeof(cl_ulong));bins=alloc(257*4);displayProbeHits=alloc(sizeof(cl_uint));allocateGrid(*grid());
            clear();
        }catch(...){release();throw;}
    }
    ~OpenCLBackend(){release();}
    const char* name()const override{return deviceName.c_str();}
    unsigned batchSize()const override{return 65536;}
    uint64_t cacheLimit()const override{return limit;}
    Storage allocate(unsigned n)override{
        auto s=std::make_shared<SeedStorage>();
        s->device={alloc(size_t(n)*sizeof(Seed)),[](void* p){clReleaseMemObject(static_cast<cl_mem>(p));}};return s;
    }
    unsigned generate(SeedStorage& out,uint64_t first,unsigned n,const Frame& f,const Reproject& r,int iter,PotentialProposal& p)override{
        if(const auto* data=feedback.prepare(p)){
            if(data->size()>atlasCapacity){
                auto larger=alloc(data->size()*sizeof(cl_float4));
                clReleaseMemObject(atlas);atlas=larger;atlasCapacity=data->size();
            }
            ck(clEnqueueWriteBuffer(gen,atlas,CL_TRUE,0,data->size()*sizeof(cl_float4),data->data(),0,nullptr,nullptr),"atlas upload");
        }
        const cl_uint cells=feedback.cellCount();
        const bool feedbackNeeded=!p.fixedDistribution();
        const size_t countBytes=feedbackNeeded?(cells+1)*4:4;
        zero(gen,counts,countBytes);if(feedbackNeeded)zero(gen,sums,cells*4);
        cl_uint i=0;arg(make,i,atlas);arg(make,i,cells);arg(make,i,p.domainCode());arg(make,i,cl_ulong(first));
        arg(make,i,static_cast<cl_mem>(out.device.get()));arg(make,i,counts);arg(make,i,sums);arg(make,i,n);arg(make,i,iter);arg(make,i,minEscape(f));
        geometry(make,i,samplingFrame(f,r,p.domainCode()));arg(make,i,cl_float(f.bailout2));axes(make,i,f,r);camera(make,i,r);
        arg(make,i,cl_float(r.thickness));arg(make,i,r.depthMode);arg(make,i,r.slabMode);
        arg(make,i,r.grid->width);arg(make,i,r.grid->height);
        launch(gen,make,n);read(gen,counts,0,countBytes,feedback.counts.data());
        if(feedbackNeeded)read(gen,sums,0,cells*4,feedback.sums.data());
        return feedback.finish(p,n);
    }
    void reclassify(SeedStorage& out,const SeedStorage& in,unsigned n,const Frame& f,const Reproject&,int iter)override{
        if(!n)return;
        cl_uint i=0;arg(reclass,i,static_cast<cl_mem>(out.device.get()));arg(reclass,i,static_cast<cl_mem>(in.device.get()));
        arg(reclass,i,n);arg(reclass,i,iter);arg(reclass,i,minEscape(f));geometry(reclass,i,f);arg(reclass,i,cl_float(f.bailout2));
        launch(gen,reclass,n);ck(clFinish(gen),"publish reclassified candidate block");
    }
    void append(SeedStorage& dst,unsigned at,const SeedStorage& src,unsigned first,unsigned n)override{
        ck(clEnqueueCopyBuffer(gen,static_cast<cl_mem>(src.device.get()),static_cast<cl_mem>(dst.device.get()),
            size_t(first)*sizeof(Seed),size_t(at)*sizeof(Seed),size_t(n)*sizeof(Seed),0,nullptr,nullptr),"append orbit block");
        ck(clFinish(gen),"publish orbit block");
    }
    unsigned probeCurrent(const SeedStorage& s,unsigned n,unsigned samples,const Frame& f,const Reproject& r,int classificationLimit){
        samples=std::min({n,samples,128u});if(!samples)return 0;
        zero(draw,displayProbeHits,sizeof(cl_uint));cl_uint i=0;
        arg(test,i,static_cast<cl_mem>(s.device.get()));arg(test,i,n);arg(test,i,samples);arg(test,i,displayProbeHits);
        geometry(test,i,f);axes(test,i,f,r);camera(test,i,r);arg(test,i,r.depthMode);arg(test,i,r.slabMode);arg(test,i,cl_float(r.thickness));
        arg(test,i,r.grid->width);arg(test,i,r.grid->height);
        arg(test,i,classificationLimit);arg(test,i,minEscape(f));arg(test,i,cl_float(f.bailout2));
        launch(draw,test,samples);unsigned result=0;read(draw,displayProbeHits,0,sizeof(result),&result);return result;
    }
    unsigned probe(const SeedStorage& s,unsigned n,unsigned samples,const Frame& f,const Reproject& r)override{
        return probeCurrent(s,n,samples,f,r,0);
    }
    unsigned probeRetained(const SeedStorage& s,unsigned n,unsigned samples,const Frame& f,const Reproject& r,int limit)override{
        return probeCurrent(s,n,samples,f,r,limit);
    }
    void inspect(const SeedStorage& s,unsigned first,unsigned n,Seed* out,OrbitTransferRole role=OrbitTransferRole::Display)override{
        read(role==OrbitTransferRole::Generation?gen:draw,static_cast<cl_mem>(s.device.get()),size_t(first)*sizeof(Seed),size_t(n)*sizeof(Seed),out);
    }
    const Seed* downloadBlock(const SeedStorage& s,unsigned n,std::vector<Seed>& fallback)override{
        fallback.resize(n);read(gen,static_cast<cl_mem>(s.device.get()),0,size_t(n)*sizeof(Seed),fallback.data());
        return fallback.data();
    }
    Storage restoreBlock(HostSeedBuffer seeds,unsigned n,OrbitTransferRole role)override{
        auto s=allocate(n);
        ck(clEnqueueWriteBuffer(role==OrbitTransferRole::Generation?gen:draw,static_cast<cl_mem>(s->device.get()),CL_TRUE,0,size_t(n)*sizeof(Seed),
            seeds.ptr,0,nullptr,nullptr),"restore disk orbit block");
        return s;
    }
    void allocateGrid(const GridSize& g)override{
        ck(clFinish(draw),"retire display grid");
        cl_mem h=alloc(5ull*g.count*sizeof(cl_ulong)),p=nullptr;
        try{
            p=alloc(size_t(g.count)*4);zero(draw,h,5ull*g.count*sizeof(cl_ulong));ck(clFinish(draw),"initialize display grid");
        }catch(...){if(p)clReleaseMemObject(p);clReleaseMemObject(h);throw;}
        if(hist)clReleaseMemObject(hist);
        if(pixels)clReleaseMemObject(pixels);
        hist=h;pixels=p;
    }
    void clear()override{zero(draw,hist,5ull*grid()->count*8);}
    void replayCurrent(const SeedStorage& s,unsigned first,unsigned n,const Frame& f,const Reproject& r,int classificationLimit){
        if(!n)return;
        cl_uint i=0;arg(paint,i,static_cast<cl_mem>(s.device.get()));arg(paint,i,first);arg(paint,i,n);arg(paint,i,hist);
        geometry(paint,i,f);axes(paint,i,f,r);camera(paint,i,r);arg(paint,i,r.depthMode);arg(paint,i,r.slabMode);
        arg(paint,i,cl_float(r.thickness));arg(paint,i,r.grid->width);arg(paint,i,r.grid->height);
        arg(paint,i,classificationLimit);arg(paint,i,minEscape(f));arg(paint,i,cl_float(f.bailout2));
        launch(draw,paint,n);
        ck(clFinish(draw),"OpenCL replay completion");
    }
    void replay(const SeedStorage& s,unsigned first,unsigned n,const Frame& f,const Reproject& r)override{
        replayCurrent(s,first,n,f,r,0);
    }
    void replayRetained(const SeedStorage& s,unsigned first,unsigned n,const Frame& f,const Reproject& r,int limit)override{
        replayCurrent(s,first,n,f,r,limit);
    }
    bool color(std::vector<uint32_t>& px,const DrawParams& d,const AudioVisual& audio,bool refreshStats,bool allowSparse=false)override{
        const auto layout=grid();const int NPIX=layout->count;
        const auto opt=colorSettings(d,audio);
        std::array<unsigned,257> b;
        if(refreshStats){
            zero(draw,totals,3*sizeof(cl_ulong));
            cl_uint i=0;arg(visitTotals,i,hist);arg(visitTotals,i,totals);arg(visitTotals,i,NPIX);launch(draw,visitTotals,64*256,true);
            zero(draw,bins,sizeof(b));i=0;arg(stats,i,hist);arg(stats,i,totals);arg(stats,i,bins);arg(stats,i,opt);arg(stats,i,NPIX);
            launch(draw,stats,NPIX,true);read(draw,bins,0,sizeof(b),b.data());
        }
        const auto r=normalization.update(refreshStats?b.data():nullptr,d,allowSparse);
        if(!allowSparse && r.occupied<64)return false;
        cl_uint i=0;arg(colorFrame,i,hist);arg(colorFrame,i,totals);arg(colorFrame,i,pixels);arg(colorFrame,i,opt);arg(colorFrame,i,r);arg(colorFrame,i,layout->width);arg(colorFrame,i,layout->height);
        launch(draw,colorFrame,NPIX);px.resize(NPIX);read(draw,pixels,0,NPIX*4,px.data());return true;
    }
};
#endif

#if defined(USE_CUDA) || defined(BRUHT_RETAINED_TEST)
namespace retained_validation {
// Small deterministic fixtures shared by the native device self-test and the
// developer-only CPU/kernel harness. No archives or rendering window needed.
struct Fixture {
    const char* name;
    Frame frame;
    Reproject camera;
    std::vector<Seed> seeds;
    int limit=48;
};
static Fixture fixture(unsigned which){
    Fixture out{};
    static const char* names[]={"Square", "Twist 20 degrees", "reduced-plan fallback",
                               "post-launch visibility", "Twist slab visibility"};
    if(which>=std::size(names))throw std::runtime_error("Invalid retained-replay test fixture");
    out.name=names[which];
    auto& f=out.frame;auto& r=out.camera;
    for(int k=0;k<dimension;++k)f.axes[k]=basisUnit(k);
    f.e1=basisUnit(0);f.e2=basisUnit(1);f.bailout2=4;
    r.grid=std::make_shared<const GridSize>(96,64);
    r.view.centerU=r.view.centerV=0;r.view.span=4;r.depthMode=2;r.slabMode=0;
    if(which==1||which==2||which==4){
        const double angle=20*PI/180;f.u={};f.u.v[0]=std::cos(angle);
        if(which==2)f.u.v[1]=std::sin(angle);
        else f.u.v[1]=f.u.v[10]=std::sin(angle)/std::sqrt(2.);
    }
    prepareDynamics(f);
    static const float points[][2]={
        {-.75f,.125f},{.5f,0},{.375f,0},{-1.75f,.0625f},
        {0,.75f},{.125f,.875f},{.875f,.125f},{-.125f,0},
        {-.5f,.5f},{.25f,.75f},{-1.25f,.25f},{0,0}
    };
    out.seeds.resize(which==3?2:259);
    for(size_t j=0;j<out.seeds.size();++j){
        auto& s=out.seeds[j];
        const auto& p=points[j%std::size(points)];s.point.v[0]=p[0];s.point.v[1]=p[1];
        if(which==2||which==4){
            if(j%3==0)s.point.v[10]=.0625f;
            if(j%5==0)s.point.v[3]=-.0625f;
        }
        // An earlier view rejected every one of these candidates. None of
        // its escape count, flags or color potential may survive the edit.
        s.escape=0;s.weight=.5f+float(j%4)*.25f;s.logPotential=999.f;
        s.flags=SeedInteriorShortcut|SeedNumericalLimit|SeedCycleClosed;
        if(j%2)s.flags|=SeedPlanFallback;
    }
    if(which==3){
        r.view.centerU=.5;r.view.centerV=0;r.view.span=.125;
        out.seeds[0].point={};out.seeds[0].point.v[0]=.5f;
        out.seeds[1].point={};out.seeds[1].point.v[0]=.375f;
        // First seed: only q1 is visible. Second: q2 is visible, q1 is not.
    }
    if(which==4){r.depthMode=0;r.sigma=.125;r.slabMode=1;r.thickness=.0625;}
    return out;
}
static unsigned postLaunchHits(const Fixture& test,unsigned samples){
    const unsigned n=unsigned(test.seeds.size());samples=std::min({n,samples,128u});
    unsigned hits=0;
    for(unsigned j=0;j<samples;++j){
        const auto& original=test.seeds[((2ull*j+1)*n)/(2ull*samples)];
        const Seed s=classifySeed(original.point,original.weight,packPoint(test.frame.q0),
            test.frame.dynamics,float(test.frame.bailout2),test.limit,minEscape(test.frame));
        HostOrbitCursor orbit(s.point,test.frame);
        for(unsigned k=0;k<s.escape;++k){
            const auto q=orbit.advance();
            if(k&&inView(q,test.frame,test.camera)){++hits;break;}
        }
    }
    return hits;
}
}
#endif

#ifdef USE_CUDA
namespace cuda_impl {

struct BruhtCudaView {
    SeedPoint c0,e1,e2,q0;
    DynamicsPlan dynamics;
    SeedPoint f1,f2,f3,f4;
    float centerU,centerV,span,depth,depth4,sigma,thickness,bailout2;
    int depthMode,slabMode,width,height;
};
static BruhtCudaView cudaView(const Frame& f,const Reproject& rp){
    BruhtCudaView out{};
    auto put=[](SeedPoint& dst,const Sedenion& q){std::copy_n(q.v,dimension,dst.v);};
    put(out.c0,f.c0);put(out.e1,f.e1);put(out.e2,f.e2);put(out.q0,f.q0);
    put(out.f1,f.axes[0]);put(out.f2,f.axes[1]);put(out.f3,f.axes[rp.normal(0)]);put(out.f4,f.axes[rp.normal(1)]);
    out.centerU=float(rp.view.centerU);out.centerV=float(rp.view.centerV);
    out.width=rp.grid->width;out.height=rp.grid->height;
    out.span=float(rp.view.span);out.depth=float(rp.depth(0));out.depth4=float(rp.depth(1));
    out.sigma=float(rp.sigma);out.thickness=float(rp.thickness);
    out.bailout2=float(f.bailout2);out.dynamics=f.dynamics;
    out.depthMode=rp.depthMode;out.slabMode=rp.slabMode;
    return out;
}
__device__ __forceinline__ SeedPoint madd(const SeedPoint& a,const SeedPoint& b,float scale){
    SeedPoint result;
    #pragma unroll
    for(int i=0;i<dimension;++i)result.v[i]=a.v[i]+b.v[i]*scale;
    return result;
}
__device__ __forceinline__ float dot16(const SeedPoint& a,const SeedPoint& b){
    float sum=0;
    #pragma unroll
    for(int i=0;i<dimension;++i)sum+=a.v[i]*b.v[i];
    return sum;
}
__device__ __forceinline__ unsigned long long mix64(unsigned long long x){
    x+=0x9e3779b97f4a7c15ULL;
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;
    return x^(x>>31);
}
__device__ __forceinline__ float rnd(unsigned long long x){return float(mix64(x)>>40)*0x1.0p-24f;}


template<class Launch> static void dispatchDynamics(const DynamicsPlan& p,Launch launch){
    using I0=std::integral_constant<int,0>;using I1=std::integral_constant<int,1>;
    using I2=std::integral_constant<int,2>;using I3=std::integral_constant<int,3>;
    using I4=std::integral_constant<int,4>;using I8=std::integral_constant<int,8>;using I16=std::integral_constant<int,16>;
    if(p.kernel==DynamicsKernel::Square){launch(I0{},I16{},I0{});return;}
    if(p.kernel==DynamicsKernel::ComplexTensor){launch(I2{},I2{},I0{});return;}
    if(p.dimension==2){launch(I1{},I2{},I0{});return;}
    if(p.dimension==4){launch(I1{},I4{},I0{});return;}
    if(p.dimension==8){launch(I1{},I8{},I0{});return;}
    if(p.family==1){launch(I1{},I16{},I1{});return;}
    if(p.family==2){launch(I1{},I16{},I2{});return;}
    if(p.family==3){launch(I1{},I16{},I3{});return;}
    launch(I1{},I16{},I0{});
}
// Rare invalid/restored reduced-plan points take an out-of-line full kernel;
// their SeedPlanFallback bit records this expansion. Normal specialized paths
// do not carry the full evaluator's register footprint through every iteration.
__device__ __noinline__ Seed classifyFallback(SeedPoint c,float weight,BruhtCudaView f,int limit,int minimum){
    return classifySeedStatic<1,16,0>(c,weight,f.q0,f.dynamics,f.bailout2,limit,minimum);
}

template<int Kernel,int Dim,int Family>
__global__ void generateKernel(const float4* atlas,unsigned cells,int disk,unsigned long long first,
        Seed* out,unsigned* counts,unsigned* sums,unsigned trials,BruhtCudaView f,int maxIter,int minimum,bool collectFeedback){
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=trials)return;
    unsigned long long trial=first+i;

    unsigned lo=0,hi=cells-1;
    const float selector=rnd(4*trial);
    while(lo<hi){
        unsigned mid=lo+(hi-lo)/2;
        if(disk==4 ? atlas[mid].w<=selector : atlas[mid].w<selector)lo=mid+1;else hi=mid;
    }
    const float4 cell=atlas[lo];
    const float x=cell.x+cell.z*rnd(4*trial+1),y=cell.y+cell.z*rnd(4*trial+2);
    float u=-2.f+3.f*x,v=-1.5f+3.f*y;
    if(disk==3){
        const float4 next=atlas[(lo+1)%cells];
        const float radius=sqrtf(rnd(4*trial+1)),t=rnd(4*trial+2);
        u=radius*((1.f-t)*cell.x+t*next.x);v=radius*((1.f-t)*cell.y+t*next.y);
    }else if(disk==4){u=x-.5f;v=y-.5f;}else if(disk){
        const float sx=2.f*x-1.f,sy=2.f*y-1.f;
        float radius=0.f,angle=0.f;
        if(fabsf(sx)>fabsf(sy)){radius=sx;angle=.7853981634f*(sy/sx);}
        else if(sy!=0.f){radius=sy;angle=1.5707963268f-.7853981634f*(sx/sy);}
        const float scale=disk==2?2.f:1.692568751f,center=disk==2?0.f:-.5f;
        u=center+scale*radius*cosf(angle);v=scale*radius*sinf(angle);
    }
    SeedPoint cc=madd(madd(f.c0,f.e1,u),f.e2,v);
    Seed seed;
    if constexpr(Dim<16){
        if(pointDynamics(f.dynamics,cc,f.q0).dimension!=Dim)seed=classifyFallback(cc,1.f,f,maxIter,minimum);
        else seed=classifySeedStatic<Kernel,Dim,Family>(cc,1.f,f.q0,f.dynamics,f.bailout2,maxIter,minimum);
    }else seed=classifySeedStatic<Kernel,Dim,Family>(cc,1.f,f.q0,f.dynamics,f.bailout2,maxIter,minimum);
    out[i]=seed;
    // Every attempted seed is retained, so its total is already known on the
    // host. Only adaptive proposals need per-cell observations.
    if(!collectFeedback || seed.escape==0)return;
    atomicAdd(counts+1+lo,1u);
    atomicAdd(sums+lo,(unsigned)(4096.f*fminf(1.f,seed.escape/140.f)));

}
template<int Kernel,int Dim,int Family>
__device__ __forceinline__ void replayOne(Seed seed,
  BruhtCudaView f,unsigned long long* hist){
    if(!seed.escape)return;
    const SeedPoint c=seed.point;
    SeedPoint q=f.q0;
    const DynamicsPlan plan=pointDynamics(f.dynamics,c,f.q0);
    const SeedPoint p1=f.f1,p2=f.f2,p3=f.f3,p4=f.f4;
    const int width=f.width,height=f.height,countPixels=width*height;
    const float inv=min(width,height)/f.span;
    unsigned long long salt=seed.escape;
    #pragma unroll
    for(int i=0;i<dimension;i+=2)
        salt=mix64(salt^((unsigned long long)__float_as_uint(seed.point.v[i])<<32)^__float_as_uint(seed.point.v[i+1]));
    unsigned int potential=0u;
    if constexpr(Kernel==0)potential=(unsigned int)fminf(65535.f,floorf(fmaxf(0.f,seed.logPotential)*16.f+.5f));
    // Each visit is a pure function of the recorded seed, view and step.
    for(unsigned int step=0;step<seed.escape;++step){
        q=orbitStepStatic<Kernel,Dim,Family>(q,c,plan);
        const float sx=(dot16(q,p1)-f.centerU)*inv+width*.5f;
        const float sy=(dot16(q,p2)-f.centerV)*inv+height*.5f;
        if(!(sx>=0.f && sx<width && sy>=0.f && sy<height))continue;
        const int x=int(sx),y=int(sy);
        const float z=dot16(q,p3)-f.depth;
        float weight=1.f;
        if(f.depthMode==0){if(fabsf(z)>f.sigma)continue;}
        else if(f.depthMode==1){
            if(fabsf(z)>3.f*f.sigma)continue;
            float v=z/f.sigma;weight=expf(-.5f*v*v);
        }
        if(f.slabMode){
            const float z4=dot16(q,p4)-f.depth4;
            if(f.slabMode==1){if(fabsf(z4)>f.thickness)continue;}
            else{
                if(fabsf(z4)>3.f*f.thickness)continue;
                const float v=z4/f.thickness;weight*=expf(-.5f*v*v);
            }
        }
        const float exact=4096.f*weight*seed.weight;
        if(!(exact>0.f)||!isfinite(exact))continue;
        const unsigned long long key=mix64(salt^step) ^ ((unsigned long long)(unsigned)x<<32) ^ (unsigned)y;
        unsigned long long amount=(unsigned long long)floorf(exact);
        if(rnd(key)<exact-float(amount))++amount;
        if(!amount)continue;
        const float inverseExact=float(amount)/float(step+1u);
        unsigned long long inverse=(unsigned long long)floorf(inverseExact);
        if(rnd(key ^ 0x4d3c2b1a99ef0071ULL)<inverseExact-float(inverse))++inverse;
        const unsigned int pixel=y*width+x;
        const unsigned int color=orbitColorCode(potential,step+1u,Kernel==0);
        const unsigned long long channels[5]={amount,inverse,amount*color,
            inverse*color,amount*color*color/16ULL};
        for(int ch=0;ch<5;++ch)
            atomicAdd(hist+size_t(ch)*countPixels+pixel,channels[ch]);
    }
}
template<int Kernel,int Dim,int Family>
__device__ __forceinline__ bool probeOne(Seed s,BruhtCudaView f,unsigned skipLaunch=0){
    if(!s.escape)return false;
    SeedPoint q=f.q0,cc=s.point;
    const DynamicsPlan plan=pointDynamics(f.dynamics,cc,f.q0);
    const SeedPoint axis1=f.f1,axis2=f.f2,axis3=f.f3,axis4=f.f4;
    bool visible=false;
    for(unsigned k=0;k<s.escape && !visible;++k){
        q=orbitStepStatic<Kernel,Dim,Family>(q,cc,plan);
        if(k<skipLaunch)continue;
        if(!visible){
            const float sx=(dot16(q,axis1)-f.centerU)/f.span*min(f.width,f.height)/f.width+.5f,sy=(dot16(q,axis2)-f.centerV)/f.span*min(f.width,f.height)/f.height+.5f;
            visible=(sx>=0.f && sx<1.f && sy>=0.f && sy<1.f &&
                (f.depthMode==2 || fabsf(dot16(q,axis3)-f.depth)<=f.sigma*(f.depthMode==1?3.f:1.f)) &&
                (f.slabMode==0 || fabsf(dot16(q,axis4)-f.depth4)<=f.thickness*(f.slabMode==2?3.f:1.f)));
        }
    }
    return visible;
}
__device__ __noinline__ bool probeFallback(Seed s,BruhtCudaView f,unsigned skipLaunch=0){return probeOne<1,16,0>(s,f,skipLaunch);}
__device__ __noinline__ void replayFallback(Seed s,BruhtCudaView f,unsigned long long* hist){replayOne<1,16,0>(s,f,hist);}
template<int Kernel,int Dim,int Family>
__global__ void probeVisibility(const Seed* seeds,unsigned count,unsigned samples,BruhtCudaView f,unsigned* hits){
    unsigned j=threadIdx.x;if(j>=samples)return;
    const Seed seed=seeds[((2ull*j+1)*count)/(2ull*samples)];bool hit;
    if constexpr(Dim<16){
        if(seed.flags&SeedPlanFallback)hit=probeFallback(seed,f);
        else hit=probeOne<Kernel,Dim,Family>(seed,f);
    }else hit=probeOne<Kernel,Dim,Family>(seed,f);
    if(hit)atomicAdd(hits,1u);
}
template<int Kernel,int Dim,int Family>
__global__ void replayKernel(const Seed* seeds,unsigned int n,
  BruhtCudaView f,unsigned long long* hist){
    const unsigned int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=n)return;
    const Seed seed=seeds[id];
    if constexpr(Dim<16){
        if(seed.flags&SeedPlanFallback){replayFallback(seed,f,hist);return;}
    }
    replayOne<Kernel,Dim,Family>(seed,f,hist);
}

template<int Kernel,int Dim,int Family>
__device__ __forceinline__ Seed retainedClassification(Seed source,BruhtCudaView f,int limit,int minimum){
    if constexpr(Dim<16){
        if(pointDynamics(f.dynamics,source.point,f.q0).dimension!=Dim)
            return classifyFallback(source.point,source.weight,f,limit,minimum);
    }
    return classifySeedStatic<Kernel,Dim,Family>(source.point,source.weight,f.q0,f.dynamics,f.bailout2,limit,minimum);
}
template<int Kernel,int Dim,int Family>
__global__ void replayRetainedKernel(const Seed* seeds,unsigned count,BruhtCudaView f,
                                    unsigned long long* hist,int limit,int minimum){
    const unsigned id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=count)return;
    const Seed seed=retainedClassification<Kernel,Dim,Family>(seeds[id],f,limit,minimum);
    if constexpr(Dim<16){
        if(seed.flags&SeedPlanFallback){replayFallback(seed,f,hist);return;}
    }
    replayOne<Kernel,Dim,Family>(seed,f,hist);
}
template<int Kernel,int Dim,int Family>
__global__ void probeRetainedVisibility(const Seed* seeds,unsigned count,unsigned samples,BruhtCudaView f,
                                       unsigned* hits,int limit,int minimum){
    const unsigned j=threadIdx.x;if(j>=samples)return;
    const Seed original=seeds[((2ull*j+1)*count)/(2ull*samples)];
    const Seed seed=retainedClassification<Kernel,Dim,Family>(original,f,limit,minimum);
    bool hit;
    if constexpr(Dim<16){
        if(seed.flags&SeedPlanFallback)hit=probeFallback(seed,f,1);
        else hit=probeOne<Kernel,Dim,Family>(seed,f,1);
    }else hit=probeOne<Kernel,Dim,Family>(seed,f,1);
    if(hit)atomicAdd(hits,1u);
}

template<int Kernel,int Dim,int Family>
__global__ void reclassifyKernel(Seed* out,const Seed* input,unsigned count,BruhtCudaView f,int limit,int minimum){
    const unsigned id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=count)return;
    const Seed source=input[id];
    if constexpr(Dim<16){
        if(pointDynamics(f.dynamics,source.point,f.q0).dimension!=Dim){out[id]=classifyFallback(source.point,source.weight,f,limit,minimum);return;}
    }
    out[id]=classifySeedStatic<Kernel,Dim,Family>(source.point,source.weight,f.q0,f.dynamics,f.bailout2,limit,minimum);
}

__device__ inline ColorSample readColor(const unsigned long long* h,unsigned i,ColorSettings opt,int countPixels){
    return colorSample((float)h[i],(float)h[countPixels+i],(float)h[2*countPixels+i],(float)h[3*countPixels+i],(float)h[4*countPixels+i],opt);
}
__global__ void visitTotalsKernel(const unsigned long long* h,unsigned long long* totals,int countPixels){
    __shared__ unsigned long long mass[256],peak[256];
    __shared__ unsigned occupied[256];
    const unsigned lane=threadIdx.x;
    unsigned long long m=0,p=0;unsigned n=0;
    for(unsigned i=blockIdx.x*blockDim.x+lane;i<countPixels;i+=gridDim.x*blockDim.x){
        const auto visits=h[i];m+=visits;if(visits>p)p=visits;n+=(visits!=0);
    }
    mass[lane]=m;peak[lane]=p;occupied[lane]=n;
    __syncthreads();
    for(unsigned stride=128;stride;stride>>=1){
        if(lane<stride){
            mass[lane]+=mass[lane+stride];occupied[lane]+=occupied[lane+stride];
            if(peak[lane+stride]>peak[lane])peak[lane]=peak[lane+stride];
        }
        __syncthreads();
    }
    if(lane==0){
        atomicAdd(totals,mass[0]);atomicAdd(totals+1,(unsigned long long)occupied[0]);
        atomicMax(totals+2,peak[0]);
    }
}
__device__ inline float visitScale(const unsigned long long* totals){
    auto m=totals[0],n=totals[1];
    if(n>1){m-=totals[2];--n;}
    return m?4096.f*float(n)/float(m):1.f;
}
__global__ void colorStatsKernel(const unsigned long long* h,const unsigned long long* totals,unsigned* bins,ColorSettings opt,int countPixels){
    opt.visitScale=visitScale(totals);
    __shared__ unsigned localBins[257];
    unsigned lid=threadIdx.x,i=blockIdx.x*blockDim.x+threadIdx.x;
    localBins[lid]=0;
    if(lid==0)localBins[256]=0;
    __syncthreads();
    if(i<countPixels && h[i]){
        atomicAdd(localBins+256,1u);
        ColorSample s=readColor(h,i,opt,countPixels);
        if(s.density>0){
            atomicAdd(localBins+min(127,(int)(s.coordinate*128.f)),1u);
            atomicAdd(localBins+128+min(127,(int)(2.f*log2f(fmaxf(1.f,s.density)))),1u);
        }
    }
    __syncthreads();
    if(localBins[lid])atomicAdd(bins+lid,localBins[lid]);
    if(lid==0 && localBins[256])atomicAdd(bins+256,localBins[256]);
}
__global__ void colorKernel(const unsigned long long* h,const unsigned long long* totals,unsigned* out,ColorSettings opt,ColorRanges ranges,int width,int height){
    const int countPixels=width*height;
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=countPixels)return;
    // Empty pixels need neither the other four histogram planes nor shading.
    // This is common immediately after a view change, especially at 4K.
    if(!h[i]){out[i]=0xff000000u;return;}
    opt.visitScale=visitScale(totals);
    ColorSample s=readColor(h,i,opt,countPixels);float grad=0.f;
    if((opt.mode==2||opt.mode==4) && i>=width && i<countPixels-width && i%width>0 && i%width<width-1 &&
       h[i-1] && h[i+1] && h[i-width] && h[i+width]){
        grad=slopeRelief(readColor(h,i-1,opt,countPixels).potential,readColor(h,i+1,opt,countPixels).potential,
                         readColor(h,i-width,opt,countPixels).potential,readColor(h,i+width,opt,countPixels).potential,s.density,ranges.white);
    }
    out[i]=shadePixel(s,opt,ranges,grad);
}
// Integer sums preserve the original stratified luminance/edge measurement.
// Only these three totals cross to the host, never the full candidate image.
__global__ void contrastKernel(const unsigned* pixels,unsigned long long* totals,int width,int height){
    __shared__ unsigned long long partial[3][256];
    const unsigned tid=threadIdx.x,k=blockIdx.x*blockDim.x+tid;
    unsigned long long sum=0,square=0,edgeSquare=0;
    if(k<FrameContrast::sampleCount(width,height)){
        int index=0,other=0;FrameContrast::samplePair(width,height,k,index,other);
        sum=FrameContrast::luminanceCode(pixels[index]);
        const long long edge=static_cast<long long>(sum)-FrameContrast::luminanceCode(pixels[other]);
        square=sum*sum;edgeSquare=static_cast<unsigned long long>(edge*edge);
    }
    partial[0][tid]=sum;partial[1][tid]=square;partial[2][tid]=edgeSquare;
    __syncthreads();
    for(unsigned step=128;step;step>>=1){
        if(tid<step)for(int c=0;c<3;++c)partial[c][tid]+=partial[c][tid+step];
        __syncthreads();
    }
    if(!tid)for(int c=0;c<3;++c)atomicAdd(totals+c,partial[c][0]);
}
__global__ void publishPixelsKernel(const unsigned* source,unsigned* destination,unsigned count,AudioColorRecipe recipe){
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count)destination[i]=modulateAudioPixel(source[i],recipe);
}
static void check(cudaError_t e,const char* what){
    if(e!=cudaSuccess)throw std::runtime_error(std::string(what)+": "+cudaGetErrorString(e));
}
enum class TransferKind { Image, ColorStats, Contrast, Atlas, Feedback, Spill, Restore, Inspection, Count };
// Optional diagnostics sample the stream timeline without adding a completion
// wait. Payload bytes are requested copy sizes, not PCIe protocol traffic.
class TransferProfile {
    static constexpr size_t categoryCount=size_t(TransferKind::Count),slotCount=64;
    struct Totals {
        uint64_t h2d=0,d2h=0,calls=0,timed=0,apiNanoseconds=0;
        double gpuMilliseconds=0;
    };
    struct Slot {
        cudaEvent_t begin{},end{};
        bool busy=false,pending=false;
        TransferKind category=TransferKind::Image;
    };
    const bool enabled;
    std::mutex mutex;
    std::array<Totals,categoryCount> totals{};
    std::array<Slot,slotCount> slots{};
    uint64_t skipped=0;
    void collect(){
        for(auto& slot:slots)if(slot.busy&&slot.pending){
            const auto status=cudaEventQuery(slot.end);
            if(status==cudaErrorNotReady)continue;
            check(status,"CUDA transfer timing completion");
            float ms=0;check(cudaEventElapsedTime(&ms,slot.begin,slot.end),"CUDA transfer timing");
            auto& total=totals[size_t(slot.category)];
            total.gpuMilliseconds+=ms;++total.timed;slot.busy=slot.pending=false;
        }
    }
public:
    explicit TransferProfile(bool active=false):enabled(active){}
    ~TransferProfile(){for(auto& slot:slots){if(slot.begin)cudaEventDestroy(slot.begin);if(slot.end)cudaEventDestroy(slot.end);}}
    TransferProfile(const TransferProfile&)=delete;
    void copy(void* dst,const void* src,size_t bytes,cudaMemcpyKind direction,cudaStream_t stream,
              TransferKind category,const char* what){
        if(!enabled || (direction!=cudaMemcpyHostToDevice&&direction!=cudaMemcpyDeviceToHost)){
            check(cudaMemcpyAsync(dst,src,bytes,direction,stream),what);return;
        }
        size_t chosen=slotCount;
        {
            std::lock_guard<std::mutex> lock(mutex);collect();
            auto& total=totals[size_t(category)];++total.calls;
            (direction==cudaMemcpyHostToDevice?total.h2d:total.d2h)+=bytes;
            for(size_t i=0;i<slots.size();++i)if(!slots[i].busy){
                auto& slot=slots[i];
                if(!slot.begin)check(cudaEventCreate(&slot.begin),"CUDA transfer timing start event");
                if(!slot.end)check(cudaEventCreate(&slot.end),"CUDA transfer timing end event");
                slot.busy=true;slot.pending=false;slot.category=category;chosen=i;break;
            }
            if(chosen==slotCount)++skipped;
        }
        try{
            if(chosen<slotCount)check(cudaEventRecord(slots[chosen].begin,stream),"CUDA transfer timing start");
            const auto before=Clock::now();
            const auto result=cudaMemcpyAsync(dst,src,bytes,direction,stream);
            const auto apiTime=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-before).count();
            check(result,what);
            if(chosen<slotCount)check(cudaEventRecord(slots[chosen].end,stream),"CUDA transfer timing end");
            std::lock_guard<std::mutex> lock(mutex);
            totals[size_t(category)].apiNanoseconds+=uint64_t(apiTime);
            if(chosen<slotCount)slots[chosen].pending=true;
        }catch(...){
            std::lock_guard<std::mutex> lock(mutex);
            if(chosen<slotCount)slots[chosen].busy=slots[chosen].pending=false;
            throw;
        }
    }
    std::string report(uint64_t waitNanoseconds,uint64_t waitCalls){
        if(!enabled)return {};
        std::lock_guard<std::mutex> lock(mutex);collect();
        uint64_t h2d=0,d2h=0,calls=0,timed=0,api=0,pending=0;double gpu=0;
        for(const auto& total:totals){h2d+=total.h2d;d2h+=total.d2h;calls+=total.calls;timed+=total.timed;api+=total.apiNanoseconds;gpu+=total.gpuMilliseconds;}
        for(const auto& slot:slots)pending+=slot.busy;
        std::ostringstream out;out<<std::fixed<<std::setprecision(2)
            <<"CUDA transfers cumulative: H2D="<<h2d<<" B D2H="<<d2h<<" B calls="<<calls
            <<" GPU-copy="<<gpu<<" ms ("<<timed<<" timed, "<<pending<<" pending, "<<skipped<<" skipped)"
            <<" host-copy-API="<<api/1.e6<<" ms host-stream-wait="<<waitNanoseconds/1.e6<<" ms/"<<waitCalls
            <<" (wait includes compute; excludes D2D/SDL/capture)";
        static constexpr const char* names[]={"image","color-stats","contrast","atlas","feedback","spill","restore","inspect"};
        for(size_t i=0;i<totals.size();++i){
            const auto& total=totals[i];if(!total.calls)continue;
            out<<"\n  "<<names[i]<<": H2D="<<total.h2d<<" B D2H="<<total.d2h<<" B calls="<<total.calls
               <<" GPU-copy="<<total.gpuMilliseconds<<" ms/"<<total.timed;
        }
        return out.str();
    }
};
struct Stream{
    struct Lifetime{
        cudaStream_t s{};
        explicit Lifetime(bool display){
            int least=0,greatest=0;
            check(cudaDeviceGetStreamPriorityRange(&least,&greatest),"CUDA stream priorities");
            check(cudaStreamCreateWithPriority(&s,cudaStreamNonBlocking,display?greatest:least),"CUDA stream");
        }
        ~Lifetime(){if(s)cudaStreamDestroy(s);}
    };
    // Published records can outlive a backend member's last direct reference.
    // Their deleters retain this owner, never an unowned raw stream handle.
    std::shared_ptr<Lifetime> owner;
    cudaStream_t s{};
    bool measureWait=false;
    std::atomic<uint64_t> waitNanoseconds{0},waitCalls{0};
    explicit Stream(bool display=false):owner(std::make_shared<Lifetime>(display)),s(owner->s){}
    Stream(const Stream&)=delete;Stream& operator=(const Stream&)=delete;
    operator cudaStream_t()const{return s;}
    void finish(){
        if(!measureWait){check(cudaStreamSynchronize(s),"CUDA stream completion");return;}
        const auto before=Clock::now();const auto result=cudaStreamSynchronize(s);
        waitNanoseconds.fetch_add(uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-before).count()),std::memory_order_relaxed);
        waitCalls.fetch_add(1,std::memory_order_relaxed);
        check(result,"CUDA stream completion");
    }
};
#if CUDART_VERSION >= 11020
struct SeedPool{
    cudaMemPool_t pool{};
    explicit SeedPool(int device,uint64_t retainedBytes){
        cudaMemPoolProps props{};
        props.allocType=cudaMemAllocationTypePinned;
        props.handleTypes=cudaMemHandleTypeNone;
        props.location.type=cudaMemLocationTypeDevice;props.location.id=device;
        check(cudaMemPoolCreate(&pool,&props),"CUDA candidate memory pool");
        try{
            // A zero release threshold returns unused backing memory at every
            // stream synchronization. Retain a bounded working set for reuse.
            check(cudaMemPoolSetAttribute(pool,cudaMemPoolAttrReleaseThreshold,&retainedBytes),"CUDA pool retention");
            // Reuse completed frees; do not make display allocations wait for
            // pending generation work merely to recycle the same address.
            int dependencies=0;
            check(cudaMemPoolSetAttribute(pool,cudaMemPoolReuseAllowInternalDependencies,&dependencies),"CUDA pool stream independence");
        }catch(...){cudaMemPoolDestroy(pool);pool=nullptr;throw;}
    }
    ~SeedPool(){if(pool)cudaMemPoolDestroy(pool);}
    SeedPool(const SeedPool&)=delete;SeedPool& operator=(const SeedPool&)=delete;
};
#endif
template<class T> struct Buffer{
    T* ptr=nullptr;
    explicit Buffer(size_t n){check(cudaMalloc((void**)&ptr,n*sizeof(T)),"CUDA working buffer");}
    ~Buffer(){cudaFree(ptr);}
    Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
};
// Reused page-locked host memory. Owners must complete the associated transfer
// before growing/reusing this buffer; different CPU roles use different buffers.
template<class T> struct PinnedBuffer{
    T* ptr=nullptr;
    size_t capacity=0;
    PinnedBuffer()=default;
    explicit PinnedBuffer(size_t count){ensure(count);}
    ~PinnedBuffer(){if(ptr)cudaFreeHost(ptr);}
    PinnedBuffer(const PinnedBuffer&)=delete;PinnedBuffer& operator=(const PinnedBuffer&)=delete;
    T* data()const{return ptr;}
    void ensure(size_t count){
        if(count<=capacity)return;
        if(count>std::numeric_limits<size_t>::max()/sizeof(T))throw std::length_error("CUDA pinned buffer size overflow");
        T* next=nullptr;
        check(cudaMallocHost(reinterpret_cast<void**>(&next),count*sizeof(T)),"CUDA pinned host buffer");
        std::swap(ptr,next);capacity=count;
        if(next)cudaFreeHost(next);
    }
};
class Backend final:public OrbitBackend{
    // Priority is a scheduling preference, not preemption of running kernels.
    Stream gen{false},draw{true};
    TransferProfile transfers;
    void copyTransfer(void* dst,const void* src,size_t bytes,cudaMemcpyKind direction,const Stream& stream,
                      TransferKind category,const char* what){
        transfers.copy(dst,src,bytes,direction,stream.s,category,what);
    }
    PinnedBuffer<Seed> generationTransfer,displayTransfer;
    PinnedBuffer<Seed>& transferBuffer(unsigned n,OrbitTransferRole role){
        // A transfer never exceeds one supported orbit block (80 MiB at the
        // largest CLI block size). Default blocks use 5 MiB; refinement is smaller.
        if(n>1048576u)throw std::length_error("CUDA orbit staging exceeds one block");
        auto& buffer=role==OrbitTransferRole::Generation?generationTransfer:displayTransfer;
        buffer.ensure(n);return buffer;
    }
    size_t atlasCapacity=8192;
    Buffer<float4> atlas{atlasCapacity};
    Buffer<unsigned> counters{8193},sums{8192},bins{257},pixels{size_t(initialGrid()->count)},displayProbeHits{1};
    Buffer<unsigned long long> hist{5ull*initialGrid()->count},totals{3};
    Buffer<unsigned long long> contrastTotals{3};
    PinnedBuffer<unsigned> colorReadback{257},probeReadback{1};
    PinnedBuffer<unsigned long long> contrastReadback{3};
    AtlasFeedback feedback;
#if CUDART_VERSION >= 11020
    std::shared_ptr<SeedPool> seedPool;
#endif
    uint64_t limit=0;
public:
    explicit Backend(bool transferStats=false):transfers(transferStats){
        gen.measureWait=draw.measureWait=transferStats;
        size_t free=0,total=0;check(cudaMemGetInfo(&free,&total),"CUDA available memory");limit=free/3;
#if CUDART_VERSION >= 11020
        int device=0,enabled=0;check(cudaGetDevice(&device),"CUDA device");
        if(cudaDeviceGetAttribute(&enabled,cudaDevAttrMemoryPoolsSupported,device)==cudaSuccess && enabled){
            const uint64_t retainedBytes=std::min<uint64_t>(limit,UINT64_C(256)*1024*1024);
            seedPool=std::make_shared<SeedPool>(device,retainedBytes);
        }
#endif
        clear();
    }
    ~Backend(){
        // Producer and drawing calls have stopped before backend destruction.
        // Complete any queued clears/frees before releasing working buffers.
        cudaStreamSynchronize(gen.s);cudaStreamSynchronize(draw.s);
    }
    const char* name()const override{return "CUDA";}
    std::string transferReport()override{
        return transfers.report(gen.waitNanoseconds.load(std::memory_order_relaxed)+draw.waitNanoseconds.load(std::memory_order_relaxed),
                                gen.waitCalls.load(std::memory_order_relaxed)+draw.waitCalls.load(std::memory_order_relaxed));
    }
    unsigned batchSize()const override{return 131072;}
    uint64_t cacheLimit()const override{return limit;}
    Storage allocate(unsigned n)override{return allocateOn(n,gen);}
    Storage allocateOn(unsigned n,const Stream& stream){
        auto s=std::make_shared<SeedStorage>();void* p=nullptr;
#if CUDART_VERSION >= 11020
        if(seedPool){
            auto pool=seedPool;auto owner=stream.owner;
            check(cudaMallocFromPoolAsync(&p,size_t(n)*sizeof(Seed),pool->pool,stream.s),"CUDA orbit block");
            s->device={p,[owner,pool](void* ptr){
                const auto error=cudaFreeAsync(ptr,owner->s);
                if(error!=cudaSuccess)std::fprintf(stderr,"CUDA candidate release: %s\n",cudaGetErrorString(error));
            }};
            return s;
        }
#endif
        check(cudaMalloc(&p,size_t(n)*sizeof(Seed)),"CUDA orbit block");
        s->device={p,[](void* ptr){cudaFree(ptr);}};return s;
    }
    unsigned generate(SeedStorage& out,uint64_t first,unsigned n,const Frame& f,const Reproject& r,
                      int limitIter,PotentialProposal& p)override{
        bool atlasUploaded=false;
        if(const auto* data=feedback.prepare(p)){
            if(data->size()>atlasCapacity){
                Buffer<float4> larger(data->size());
                std::swap(larger.ptr,atlas.ptr);atlasCapacity=data->size();
            }
            copyTransfer(atlas.ptr,data->data(),data->size()*sizeof(float4),cudaMemcpyHostToDevice,gen,TransferKind::Atlas,"CUDA atlas upload");
            atlasUploaded=true;
        }
        const unsigned cells=feedback.cellCount();
        const bool feedbackNeeded=p.feedbackEnabled();
        const size_t feedbackBytes=cells*sizeof(unsigned);
        if(feedbackNeeded){
            check(cudaMemsetAsync(counters.ptr+1,0,feedbackBytes,gen.s),"CUDA clear adaptive counts");
            check(cudaMemsetAsync(sums.ptr,0,feedbackBytes,gen.s),"CUDA clear feedback");
        }
        dispatchDynamics(f.dynamics,[&](auto kernel,auto dim,auto family){
            generateKernel<decltype(kernel)::value,decltype(dim)::value,decltype(family)::value><<<(n+255)/256,256,0,gen.s>>>(atlas.ptr,cells,p.domainCode(),first,
            static_cast<Seed*>(out.device.get()),counters.ptr,sums.ptr,n,cudaView(samplingFrame(f,r,p.domainCode()),r),limitIter,minEscape(f),feedbackNeeded);
        });
        check(cudaGetLastError(),"CUDA orbit generation");
        if(feedbackNeeded){
            copyTransfer(feedback.counts.data()+1,counters.ptr+1,feedbackBytes,cudaMemcpyDeviceToHost,gen,TransferKind::Feedback,"CUDA adaptive counts");
            copyTransfer(feedback.sums.data(),sums.ptr,feedbackBytes,cudaMemcpyDeviceToHost,gen,TransferKind::Feedback,"CUDA feedback");
            gen.finish();feedback.counts[0]=n;return feedback.finish(p,n);
        }
        // A newly uploaded pageable atlas must stay alive until its transfer
        // completes. Once resident, append's existing stream-completion barrier
        // publishes the generated seeds without an earlier host round trip.
        if(atlasUploaded)gen.finish();
        return n;
    }
    void reclassify(SeedStorage& out,const SeedStorage& in,unsigned n,const Frame& f,const Reproject& r,int iter)override{
        if(!n)return;
        dispatchDynamics(f.dynamics,[&](auto kernel,auto dim,auto family){
            reclassifyKernel<decltype(kernel)::value,decltype(dim)::value,decltype(family)::value><<<(n+255)/256,256,0,gen.s>>>(static_cast<Seed*>(out.device.get()),static_cast<const Seed*>(in.device.get()),n,cudaView(f,r),iter,minEscape(f));
        });
        check(cudaGetLastError(),"CUDA candidate reclassification");gen.finish();
    }
    void append(SeedStorage& d,unsigned at,const SeedStorage& s,unsigned first,unsigned n)override{
        check(cudaMemcpyAsync(static_cast<Seed*>(d.device.get())+at,static_cast<const Seed*>(s.device.get())+first,
            n*sizeof(Seed),cudaMemcpyDeviceToDevice,gen.s),"CUDA block append");
        gen.finish(); // publish count only after this contiguous suffix is visible.
    }
    unsigned probe(const SeedStorage& s,unsigned n,unsigned samples,const Frame& f,const Reproject& r)override{
        check(cudaMemsetAsync(counters.ptr,0,4,gen.s),"CUDA clear probe");
        dispatchDynamics(f.dynamics,[&](auto kernel,auto dim,auto family){
            probeVisibility<decltype(kernel)::value,decltype(dim)::value,decltype(family)::value><<<1,128,0,gen.s>>>(static_cast<const Seed*>(s.device.get()),n,samples,cudaView(f,r),counters.ptr);
        });
        check(cudaGetLastError(),"CUDA block probe");unsigned result=0;
        copyTransfer(&result,counters.ptr,4,cudaMemcpyDeviceToHost,gen,TransferKind::Inspection,"CUDA probe result");
        gen.finish();return result;
    }
    unsigned probeRetained(const SeedStorage& s,unsigned n,unsigned samples,const Frame& f,const Reproject& r,int limit)override{
        samples=std::min({n,samples,128u});if(!samples)return 0;
        check(cudaMemsetAsync(displayProbeHits.ptr,0,sizeof(unsigned),draw.s),"CUDA clear relevance probe");
        dispatchDynamics(f.dynamics,[&](auto kernel,auto dim,auto family){
            probeRetainedVisibility<decltype(kernel)::value,decltype(dim)::value,decltype(family)::value><<<1,128,0,draw.s>>>(
                static_cast<const Seed*>(s.device.get()),n,samples,cudaView(f,r),displayProbeHits.ptr,limit,minEscape(f));
        });
        check(cudaGetLastError(),"CUDA retained relevance probe");
        copyTransfer(probeReadback.ptr,displayProbeHits.ptr,sizeof(unsigned),cudaMemcpyDeviceToHost,draw,
            TransferKind::Inspection,"CUDA relevance result");
        draw.finish();return probeReadback.ptr[0];
    }
    void inspect(const SeedStorage& s,unsigned first,unsigned n,Seed* out,OrbitTransferRole role=OrbitTransferRole::Display)override{
        if(!n)return;
        auto& buffer=transferBuffer(n,role);auto& stream=role==OrbitTransferRole::Generation?gen:draw;
        copyTransfer(buffer.ptr,static_cast<const Seed*>(s.device.get())+first,
            size_t(n)*sizeof(Seed),cudaMemcpyDeviceToHost,stream,TransferKind::Inspection,"CUDA seed inspection");
        stream.finish();if(out!=buffer.ptr)std::copy_n(buffer.ptr,n,out);
    }
    const Seed* downloadBlock(const SeedStorage& s,unsigned n,std::vector<Seed>&)override{
        if(!n)return nullptr;
        auto& buffer=transferBuffer(n,OrbitTransferRole::Generation);
        copyTransfer(buffer.ptr,s.device.get(),size_t(n)*sizeof(Seed),cudaMemcpyDeviceToHost,gen,TransferKind::Spill,"CUDA orbit spill");
        gen.finish();return buffer.ptr;
    }
    HostSeedBuffer restoreStaging(unsigned n,OrbitTransferRole role)override{
        return HostSeedBuffer(transferBuffer(n,role).ptr);
    }
    Storage restoreBlock(HostSeedBuffer seeds,unsigned n,OrbitTransferRole role)override{
        auto& stream=role==OrbitTransferRole::Generation?gen:draw;
        if(!n)return std::make_shared<SeedStorage>();
        auto s=allocateOn(n,stream);
        auto& buffer=transferBuffer(n,role);
        // Normal archive reads already target this pinned span. An owned input
        // remains supported for callers that supply an ordinary CPU allocation.
        if(seeds.ptr!=buffer.ptr)std::copy_n(seeds.ptr,n,buffer.ptr);
        copyTransfer(s->device.get(),buffer.ptr,size_t(n)*sizeof(Seed),cudaMemcpyHostToDevice,stream,
            TransferKind::Restore,"CUDA disk orbit restore");
        // Complete before the borrowed staging span can be reused. In particular,
        // frozen producer rebuilds never upload or wait on the display stream.
        stream.finish();return s;
    }
    void allocateGrid(const GridSize& g)override{
        draw.finish();Buffer<unsigned long long> nextHist(5ull*g.count);Buffer<unsigned> nextPixels(g.count);
        check(cudaMemsetAsync(nextHist.ptr,0,5ull*g.count*sizeof(unsigned long long),draw.s),"initialize display grid");
        draw.finish();std::swap(hist.ptr,nextHist.ptr);std::swap(pixels.ptr,nextPixels.ptr);
    }
    void clear()override{check(cudaMemsetAsync(hist.ptr,0,5ull*grid()->count*sizeof(unsigned long long),draw.s),"CUDA clear histogram");}
    void replay(const SeedStorage& s,unsigned first,unsigned n,const Frame& f,const Reproject& r)override{
        dispatchDynamics(f.dynamics,[&](auto kernel,auto dim,auto family){
            replayKernel<decltype(kernel)::value,decltype(dim)::value,decltype(family)::value><<<(n+127)/128,128,0,draw.s>>>(static_cast<const Seed*>(s.device.get())+first,n,cudaView(f,r),hist.ptr);
        });
        check(cudaGetLastError(),"CUDA replay");
        draw.finish();
    }
    void replayRetained(const SeedStorage& s,unsigned first,unsigned n,const Frame& f,const Reproject& r,int limit)override{
        if(!n)return;
        dispatchDynamics(f.dynamics,[&](auto kernel,auto dim,auto family){
            replayRetainedKernel<decltype(kernel)::value,decltype(dim)::value,decltype(family)::value><<<(n+127)/128,128,0,draw.s>>>(
                static_cast<const Seed*>(s.device.get())+first,n,cudaView(f,r),hist.ptr,limit,minEscape(f));
        });
        check(cudaGetLastError(),"CUDA retained-point replay");draw.finish();
    }
private:
    bool renderColor(const DrawParams& d,const AudioVisual& audio,bool refreshStats,bool allowSparse){
        const auto layout=grid();const int NPIX=layout->count;
        const auto opt=colorSettings(d,audio);
        if(refreshStats){
            check(cudaMemsetAsync(totals.ptr,0,3*sizeof(unsigned long long),draw.s),"CUDA clear visit totals");
            visitTotalsKernel<<<64,256,0,draw.s>>>(hist.ptr,totals.ptr,NPIX);
            check(cudaGetLastError(),"CUDA visit totals");
            check(cudaMemsetAsync(bins.ptr,0,257*sizeof(unsigned),draw.s),"CUDA clear color statistics");
            colorStatsKernel<<<(NPIX+255)/256,256,0,draw.s>>>(hist.ptr,totals.ptr,bins.ptr,opt,NPIX);
            check(cudaGetLastError(),"CUDA color statistics");
            copyTransfer(colorReadback.ptr,bins.ptr,257*sizeof(unsigned),cudaMemcpyDeviceToHost,draw,
                TransferKind::ColorStats,"CUDA color ranges");
            draw.finish();
        }
        const auto ranges=normalization.update(refreshStats?colorReadback.ptr:nullptr,d,allowSparse);
        if(!allowSparse && ranges.occupied<64)return false;
        colorKernel<<<(NPIX+255)/256,256,0,draw.s>>>(hist.ptr,totals.ptr,pixels.ptr,opt,ranges,layout->width,layout->height);
        check(cudaGetLastError(),"CUDA color mapping");
        return true;
    }
public:
    bool color(std::vector<uint32_t>& dest,const DrawParams& d,const AudioVisual& audio,bool refreshStats,bool allowSparse=false)override{
        if(!renderColor(d,audio,refreshStats,allowSparse))return false;
        const auto count=grid()->count;dest.resize(count);
        copyTransfer(dest.data(),pixels.ptr,size_t(count)*sizeof(unsigned),cudaMemcpyDeviceToHost,draw,
            TransferKind::Image,"CUDA host image");
        draw.finish();return true;
    }
    bool devicePresentation()const override{return true;}
    void* presentationStream()const override{return draw.s;}
    bool colorDevice(FrameContrast& measured,const DrawParams& d,const AudioVisual& audio,bool refreshStats,bool allowSparse=false)override{
        if(!renderColor(d,audio,refreshStats,allowSparse))return false;
        const auto layout=grid();
        check(cudaMemsetAsync(contrastTotals.ptr,0,3*sizeof(unsigned long long),draw.s),"CUDA clear contrast summary");
        const auto samples=FrameContrast::sampleCount(layout->width,layout->height);
        contrastKernel<<<(samples+255)/256,256,0,draw.s>>>(pixels.ptr,contrastTotals.ptr,layout->width,layout->height);
        check(cudaGetLastError(),"CUDA contrast summary");
        copyTransfer(contrastReadback.ptr,contrastTotals.ptr,3*sizeof(unsigned long long),cudaMemcpyDeviceToHost,draw,
            TransferKind::Contrast,"CUDA contrast telemetry");
        draw.finish();
        measured=FrameContrast::fromSums(contrastReadback.ptr[0],contrastReadback.ptr[1],contrastReadback.ptr[2],samples,
                                       normalization.contributingPixels());
        return true;
    }
    void publishDevice(void* destination,const AudioVisual& audio)override{
        if(!destination)throw std::runtime_error("Missing CUDA graphics destination");
        const auto count=unsigned(grid()->count);const auto recipe=audioColorRecipe(audio);
        if(recipe.enabled){
            publishPixelsKernel<<<(count+255)/256,256,0,draw.s>>>(pixels.ptr,static_cast<unsigned*>(destination),count,recipe);
            check(cudaGetLastError(),"CUDA audio-color presentation");
        }else{
            // This is a device-local copy, not PCIe traffic.
            check(cudaMemcpyAsync(destination,pixels.ptr,size_t(count)*sizeof(unsigned),cudaMemcpyDeviceToDevice,draw.s),
                  "CUDA graphics publication");
        }
    }

};
// Opt-in device validation for the user's native CUDA build. It exercises the
// actual kernels without opening a window, archive or recording process.
static void retainedReplaySelfTest(){
    Stream stream(true);
    uint64_t binsChecked=0;unsigned probeCases=0;
    for(unsigned which=0;which<5;++which){
        const auto test=retained_validation::fixture(which);
        auto require=[&](bool ok,const char* why){if(!ok)throw std::runtime_error(
            std::string("CUDA retained-replay self-test [")+test.name+"]: "+why);};
        const unsigned n=unsigned(test.seeds.size()),samples=std::min(n,17u);
        const size_t bins=size_t(test.camera.grid->count)*5;
        const auto view=cudaView(test.frame,test.camera);
        PinnedBuffer<Seed> upload(n),sourceResult(n),freshResult(n);
        Buffer<Seed> source(n),fresh(n);
        Buffer<unsigned long long> expected(bins),actual(bins);
        PinnedBuffer<unsigned long long> expectedResult(bins),actualResult(bins);
        Buffer<unsigned> hits(1);PinnedBuffer<unsigned> hitResult(1);
        std::copy(test.seeds.begin(),test.seeds.end(),upload.ptr);
        check(cudaMemcpyAsync(source.ptr,upload.ptr,n*sizeof(Seed),cudaMemcpyHostToDevice,stream.s),"self-test retained upload");
        check(cudaMemsetAsync(expected.ptr,0,bins*sizeof(unsigned long long),stream.s),"self-test fresh histogram clear");
        check(cudaMemsetAsync(actual.ptr,0,bins*sizeof(unsigned long long),stream.s),"self-test retained histogram clear");
        check(cudaMemsetAsync(hits.ptr,0,sizeof(unsigned),stream.s),"self-test retained probe clear");
        dispatchDynamics(test.frame.dynamics,[&](auto kernel,auto dim,auto family){
            constexpr int K=decltype(kernel)::value,D=decltype(dim)::value,F=decltype(family)::value;
            reclassifyKernel<K,D,F><<<(n+127)/128,128,0,stream.s>>>(fresh.ptr,source.ptr,n,view,test.limit,minEscape(test.frame));
            check(cudaGetLastError(),"self-test fresh classification launch");
            replayKernel<K,D,F><<<(n+127)/128,128,0,stream.s>>>(fresh.ptr,n,view,expected.ptr);
            check(cudaGetLastError(),"self-test fresh replay launch");
            replayRetainedKernel<K,D,F><<<(n+127)/128,128,0,stream.s>>>(source.ptr,n,view,actual.ptr,test.limit,minEscape(test.frame));
            check(cudaGetLastError(),"self-test retained replay launch");
            probeRetainedVisibility<K,D,F><<<1,128,0,stream.s>>>(source.ptr,n,samples,view,hits.ptr,test.limit,minEscape(test.frame));
            check(cudaGetLastError(),"self-test retained probe launch");
        });
        check(cudaMemcpyAsync(sourceResult.ptr,source.ptr,n*sizeof(Seed),cudaMemcpyDeviceToHost,stream.s),"self-test retained source readback");
        check(cudaMemcpyAsync(freshResult.ptr,fresh.ptr,n*sizeof(Seed),cudaMemcpyDeviceToHost,stream.s),"self-test fresh records readback");
        check(cudaMemcpyAsync(expectedResult.ptr,expected.ptr,bins*sizeof(unsigned long long),cudaMemcpyDeviceToHost,stream.s),"self-test fresh histogram readback");
        check(cudaMemcpyAsync(actualResult.ptr,actual.ptr,bins*sizeof(unsigned long long),cudaMemcpyDeviceToHost,stream.s),"self-test retained histogram readback");
        check(cudaMemcpyAsync(hitResult.ptr,hits.ptr,sizeof(unsigned),cudaMemcpyDeviceToHost,stream.s),"self-test retained visibility readback");
        stream.finish();
        require(std::memcmp(sourceResult.ptr,upload.ptr,n*sizeof(Seed))==0,"source candidate bytes changed");
        require(std::equal(expectedResult.ptr,expectedResult.ptr+bins,actualResult.ptr),"fused replay differs from fresh classification plus replay");
        require(std::any_of(actualResult.ptr,actualResult.ptr+bins,[](auto x){return x!=0;}),"histogram fixture contributed no visits");
        require(hitResult.ptr[0]==retained_validation::postLaunchHits(test,samples),"sampled visibility differs from CPU post-launch visibility");
        if(which==2){
            require(test.frame.dynamics.dimension==2,"fallback fixture is not reduced");
            for(unsigned j=0;j<n;++j){
                const bool outside=test.seeds[j].point.v[10]!=0||test.seeds[j].point.v[3]!=0;
                require(bool(freshResult.ptr[j].flags&SeedPlanFallback)==outside,"fallback follows stale flags instead of candidate support");
            }
        }
        if(which==3)require(hitResult.ptr[0]==1,"launch point incorrectly counted as retained relevance");
        binsChecked+=bins;++probeCases;
    }
    std::cout<<"CUDA retained replay: "<<binsChecked<<" exact histogram bins; "<<probeCases
             <<" CPU-matched post-launch probes; rejected candidates, reduced-plan fallback and immutable sources: PASS\n";
}
static void presentationSelfTest(){
    auto require=[](bool value,const char* why){if(!value)throw std::runtime_error(std::string("CUDA presentation self-test: ")+why);};
    Stream stream(true);
    unsigned contrastCases=0;
    for(const auto size:std::array<std::pair<int,int>,6>{{{1,1},{1,137},{137,1},{63,65},{257,193},{3840,2160}}}){
        const GridSize grid(size.first,size.second);const auto count=size_t(grid.count);
        std::vector<uint32_t> host(count);
        PinnedBuffer<unsigned> upload(count);Buffer<unsigned> device(count);
        Buffer<unsigned long long> sums(3);PinnedBuffer<unsigned long long> result(3);
        for(size_t k=0;k<count;++k)host[k]=upload.ptr[k]=0xff000000u|(uint32_t(hash64(k))&0x00ffffffu);
        check(cudaMemcpyAsync(device.ptr,upload.ptr,count*sizeof(unsigned),cudaMemcpyHostToDevice,stream.s),"self-test contrast upload");
        check(cudaMemsetAsync(sums.ptr,0,3*sizeof(unsigned long long),stream.s),"self-test contrast clear");
        const auto samples=FrameContrast::sampleCount(grid.width,grid.height);
        contrastKernel<<<(samples+255)/256,256,0,stream.s>>>(device.ptr,sums.ptr,grid.width,grid.height);
        check(cudaGetLastError(),"self-test contrast launch");
        check(cudaMemcpyAsync(result.ptr,sums.ptr,3*sizeof(unsigned long long),cudaMemcpyDeviceToHost,stream.s),"self-test contrast readback");
        stream.finish();
        const auto expected=FrameContrast::measure(grid,host,177);
        const auto actual=FrameContrast::fromSums(result.ptr[0],result.ptr[1],result.ptr[2],samples,177);
        require(expected.mean==actual.mean&&expected.rms==actual.rms&&expected.edgeRms==actual.edgeRms,"device contrast differs from CPU");
        ++contrastCases;
    }
    constexpr unsigned count=32768;
    PinnedBuffer<unsigned> upload(count),download(count);Buffer<unsigned> source(count),output(count);
    for(unsigned k=0;k<count;++k)upload.ptr[k]=0xff000000u|(uint32_t(hash64(k+57))&0x00ffffffu);
    check(cudaMemcpyAsync(source.ptr,upload.ptr,count*sizeof(unsigned),cudaMemcpyHostToDevice,stream.s),"self-test audio upload");
    unsigned worst=0,cases=0;
    for(int mode=0;mode<8;++mode)for(int variant=0;variant<3;++variant){
        AudioVisual audio;audio.enabled=true;audio.color=variant!=0;audio.mode=mode;
        audio.overall=variant==1?0:.23;audio.pitchHue=.37;audio.octaveHue=.73;audio.pitchStrength=.82;
        for(int k=0;k<12;++k)audio.chroma[k]=rand01(k+19);
        for(int k=0;k<3;++k)for(int j=0;j<3;++j)audio.mixing[k][j]=rand01(k*3+j+87);
        const auto recipe=audioColorRecipe(audio);
        publishPixelsKernel<<<(count+255)/256,256,0,stream.s>>>(source.ptr,output.ptr,count,recipe);
        check(cudaGetLastError(),"self-test audio launch");
        check(cudaMemcpyAsync(download.ptr,output.ptr,count*sizeof(unsigned),cudaMemcpyDeviceToHost,stream.s),"self-test audio readback");
        stream.finish();
        for(unsigned k=0;k<count;++k){
            const auto expected=modulateAudioPixel(upload.ptr[k],recipe),actual=download.ptr[k];
            require((actual>>24)==255,"alpha changed");
            for(unsigned channel=0;channel<3;++channel){
                const unsigned delta=unsigned(std::abs(int((actual>>(channel*8))&255)-int((expected>>(channel*8))&255)));
                worst=std::max(worst,delta);
                // Host/device contraction can straddle a final 8-bit truncation.
                require(delta<=unsigned(recipe.enabled?1:0),"audio color differs by more than one code value");
            }
        }
        ++cases;
    }
    std::cout<<"CUDA presentation kernels: "<<contrastCases<<" exact contrast cases through 4K; "<<cases
             <<" audio cases, maximum channel delta "<<worst<<": PASS\n";
}
}
#endif

enum class OrbitReadStatus { Ready, Retired, Deferred };

// A session-local file of fixed-size slots. A snapshot may outlive its slot,
// so every read checks the unique block ID under the same lock as the seek.
class OrbitDiskCache {
    struct CloseFile{void operator()(std::FILE* f)const{std::fclose(f);}};
    std::unique_ptr<std::FILE,CloseFile> file;
    const std::filesystem::path directory;
    const unsigned blockSize;
    const size_t capacity;
    std::vector<uint64_t> owners;
    std::vector<unsigned> lengths;
    std::vector<size_t> unused;
    size_t oldest=0;
    std::mutex io;
    std::atomic<bool> writable;
    std::atomic<uint64_t> activeEpoch{1};
    void openFile(){
        namespace fs=std::filesystem;
        const fs::path dir=storage_paths::prepareDirectory(directory.u8string(),"orbit disk cache");
#ifdef _WIN32
        // Exclusive creation permits simultaneous sessions. Windows removes
        // this file when the last handle closes, including after process exit.
        int fd=-1;
        for(unsigned attempt=0;attempt<100 && fd<0;++attempt){
            auto path=dir/("orbits-"+std::to_string(_getpid())+"-"+std::to_string(attempt)+".tmp");
            fd=_wopen(path.c_str(),_O_CREAT|_O_EXCL|_O_RDWR|_O_BINARY|_O_TEMPORARY,_S_IREAD|_S_IWRITE);
            if(fd<0 && errno!=EEXIST)break;
        }
        if(fd>=0){file.reset(_fdopen(fd,"w+b"));if(!file)_close(fd);}
#else
        auto name=(dir/"orbits-XXXXXX").string();
        int fd=mkstemp(name.data());
        if(fd>=0){
            if(::unlink(name.c_str())==0)file.reset(fdopen(fd,"w+b"));
            if(!file)::close(fd);
        }
#endif
        if(!file)throw std::system_error(errno,std::generic_category(),"open orbit cache");
    }
    bool seek(size_t slot,unsigned first){
        const uint64_t offset=(uint64_t(slot)*blockSize+first)*sizeof(Seed);
#ifdef _WIN32
        return _fseeki64(file.get(),static_cast<int64_t>(offset),SEEK_SET)==0;
#else
        static_assert(sizeof(off_t)>=8,"Enable 64-bit file offsets for the orbit cache");
        return fseeko(file.get(),static_cast<off_t>(offset),SEEK_SET)==0;
#endif
    }
    bool ownsRange(size_t slot,uint64_t id,unsigned first,unsigned n)const{
        if(slot>=owners.size() || owners[slot]!=id)return false;
        if(first>lengths[slot] || n>lengths[slot]-first)
            throw std::runtime_error("Orbit archive read exceeds the published record range");
        return true;
    }
    void readLocked(size_t slot,unsigned first,unsigned n,Seed* out){
        if(n && (!seek(slot,first) || std::fread(out,sizeof(Seed),n,file.get())!=n))
            throw std::runtime_error("Unable to read retained orbit block from disk");
    }
public:
    OrbitDiskCache(uint64_t bytes,unsigned block,const std::string& dir):
        directory(dir),blockSize(block),capacity(block?bytes/(block*sizeof(Seed)):0),writable(capacity!=0){}
    bool enabled()const{return writable.load();}
    void advanceEpoch(uint64_t epoch){
        // A dynamics epoch changes classification, not ownership of immutable
        // candidate points. Unique block IDs protect archive slots across edits.
        auto before=activeEpoch.load();
        while(before<epoch&&!activeEpoch.compare_exchange_weak(before,epoch)){}
    }
    void discard(size_t slot,uint64_t id){
        std::lock_guard<std::mutex> lock(io);
        if(slot<owners.size() && owners[slot]==id){owners[slot]=0;lengths[slot]=0;unused.push_back(slot);}
    }
    bool store(uint64_t epoch,uint64_t id,const Seed* seeds,unsigned count,size_t& slot,uint64_t& displaced){
        std::lock_guard<std::mutex> lock(io);
        displaced=0;
        if(!writable)return false;
        advanceEpoch(epoch);
        if(!id || count>blockSize)throw std::runtime_error("Invalid orbit archive block");
        try{
            if(!file)openFile();
            if(!unused.empty()){slot=unused.back();unused.pop_back();}
            else if(owners.size()<capacity){slot=owners.size();owners.push_back(0);lengths.push_back(0);}
            else{slot=oldest;oldest=(oldest+1)%capacity;}
            displaced=owners[slot];owners[slot]=0;lengths[slot]=0;
            if(!seek(slot,0) || std::fwrite(seeds,sizeof(Seed),count,file.get())!=count || std::fflush(file.get())!=0)
                throw std::system_error(errno,std::generic_category(),"write orbit cache");
            lengths[slot]=count;owners[slot]=id;
            return true;
        }catch(const std::exception& e){
            writable=false;
            std::cerr<<"Disk cache writes stopped: "<<e.what()<<". Continuing with the memory cache.\n";
            return false;
        }
    }
    bool read(size_t slot,uint64_t id,unsigned first,unsigned n,Seed* out){
        std::lock_guard<std::mutex> lock(io);
        if(!ownsRange(slot,id,first,n))return false;
        readLocked(slot,first,n,out);
        return true;
    }
    OrbitReadStatus readRange(size_t slot,uint64_t id,unsigned first,unsigned n,
                              HostSeedBuffer& out,OrbitBackend& backend,OrbitTransferRole role,bool nonblocking){
        // The display must not queue behind a large producer write. A deferred
        // read keeps its replay prefix unchanged and is retried on a later frame.
        std::unique_lock<std::mutex> lock(io,std::defer_lock);
        if(nonblocking){if(!lock.try_lock())return OrbitReadStatus::Deferred;}
        else lock.lock();
        if(!ownsRange(slot,id,first,n))return OrbitReadStatus::Retired;
        // Check the slot ID before allocating: a stale snapshot can otherwise
        // allocate and discard many entire blocks without replaying a record.
        out=backend.restoreStaging(n,role);
        readLocked(slot,first,n,out.ptr);
        return OrbitReadStatus::Ready;
    }
};

struct ArchivedBlock{
    std::shared_ptr<OrbitDiskCache> file;
    size_t slot=0;
};

// Small immutable sampling-view metadata, shared by every block generated for
// one request. Camera distance is only an initial relevance prior; Projection
// replaces it with bounded current-orbit probes. Neither is an admission or
// eviction criterion.
struct OrbitSamplingView{
    Sedenion center,x,y;
    double radius=1;
    OrbitSamplingView(const Frame& f,const Reproject& r):
        center(cameraPosition(f,r)),x(f.axes[0]),y(f.axes[1]),
        radius(std::max(1.e-12,r.view.span*.5*std::hypot(double(r.grid->width),double(r.grid->height))/r.grid->shortSide)){}
    double relevanceDistance(const OrbitSamplingView& target)const{
        const auto delta=center-target.center;
        const double scale=radius+target.radius;
        const double xx=dot(x,target.x),xy=dot(x,target.y),yx=dot(y,target.x),yy=dot(y,target.y);
        const double overlap=std::clamp(.5*(xx*xx+xy*xy+yx*yx+yy*yy),0.,1.);
        const double sizeDifference=std::log(radius/target.radius);
        return dot(delta,delta)/(scale*scale)+(1.-overlap)+.25*sizeDifference*sizeDifference;
    }
};
struct OrbitBlock{
    uint64_t id=0;
    Storage data;
    unsigned count=0;
    uint64_t publicationView=0; // actual generating view; seals a mixed-view tail
    uint64_t classificationEpoch=1; // epoch of the stored escape/flags, not point ownership
    std::shared_ptr<const ArchivedBlock> archive;
    std::shared_ptr<const OrbitSamplingView> samplingView;
    bool inspect(OrbitBackend& b,unsigned at,unsigned n,Seed* out)const{
        if(at>count || n>count-at)throw std::runtime_error("Orbit inspection exceeds its published prefix");
        if(data){b.inspect(*data,at,n,out);return true;}
        return archive && archive->file && archive->file->read(archive->slot,id,at,n,out);
    }
    Storage loadRange(OrbitBackend& b,unsigned at,unsigned n,OrbitReadStatus& status,bool nonblocking=false,
                      OrbitTransferRole role=OrbitTransferRole::Display)const{
        if(at>count || n>count-at)throw std::runtime_error("Orbit restore exceeds its published prefix");
        HostSeedBuffer seeds;
        if(data){
            status=OrbitReadStatus::Ready;
            if(at==0 && n==count)return data;
            seeds=b.restoreStaging(n,role);b.inspect(*data,at,n,seeds.ptr,role);
        }else{
            if(!archive || !archive->file){status=OrbitReadStatus::Retired;return {};}
            status=archive->file->readRange(archive->slot,id,at,n,seeds,b,role,nonblocking);
            if(status!=OrbitReadStatus::Ready)return {};
        }
        return b.restoreBlock(std::move(seeds),n,role);
    }
    Storage load(OrbitBackend& b,OrbitTransferRole role=OrbitTransferRole::Display)const{
        OrbitReadStatus status;
        return loadRange(b,0,count,status,false,role);
    }
};
struct CacheSnapshot{
    GridPtr grid=initialGrid();
    std::vector<OrbitBlock> blocks;
    size_t hotBlocks=0;
    uint64_t epoch=1,view=1,trials=0,viewTrials=0,accepted=0,evicted=0,seedCursor=0;
    int classificationLimit=1200;
    bool rebuilding=false;
    size_t size()const{size_t n=0;for(auto& b:blocks)n+=b.count;return n;}
};
struct ProducerTelemetry {
    uint64_t epoch=0,view=0,seedCursor=0,candidates=0;
    bool rebuilding=false;
};

// Scheduling policy only; OrbitProducer owns the mutex around all mutation.
// Headless measurements use complete backend batches without presentation or
// storage pacing. Interactive work earns bounded credits from presented views.
class GenerationBudget {
public:
    struct InteractiveDefaults {
        static constexpr unsigned generationMBs=64;
        static constexpr uint64_t discoveryPerPresentation=4096;
        static constexpr uint64_t queuedBatches=2;
    };
private:
    const bool unlimited;
    const unsigned quantum;
    const uint64_t bytesPerSecond;
    uint64_t credits=0;
    Clock::time_point notBefore;
public:
    GenerationBudget(unsigned backendBatch,unsigned blockSize,bool headless,unsigned generationMBs=InteractiveDefaults::generationMBs,
                     Clock::time_point now=Clock::now()):
        unlimited(headless),quantum(std::max(1u,headless?backendBatch:std::min(backendBatch,blockSize))),
        bytesPerSecond(uint64_t(generationMBs)*1024*1024),
        credits(quantum),notBefore(now){}
    unsigned batchSize()const{return quantum;}
    bool hasCredit()const{return unlimited||credits>=quantum;}
    Clock::time_point readyAt()const{return unlimited||!bytesPerSecond?Clock::time_point::min():notBefore;}
    bool acquire(Clock::time_point now){
        if(unlimited)return true;
        if(credits<quantum||(bytesPerSecond&&now<notBefore))return false;
        credits-=quantum;
        if(bytesPerSecond)notBefore=now+std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double>(double(quantum)*sizeof(Seed)/bytesPerSecond));
        return true;
    }
    void presented(uint64_t replayedThisFrame){
        if(unlimited)return;
        const uint64_t grant=std::min<uint64_t>(quantum,std::max(InteractiveDefaults::discoveryPerPresentation,replayedThisFrame));
        credits=std::min<uint64_t>(InteractiveDefaults::queuedBatches*quantum,credits+grant);
    }
    void resume(){credits=std::max<uint64_t>(credits,quantum);}
    void resetEpoch(){
        credits=quantum;
        // Keep the storage deadline across rapid edits, so epoch changes
        // cannot bypass the global interactive byte budget.
    }
};

class OrbitProducer {
    OrbitBackend& backend;
    const Options opt;
    const unsigned blockSize;
    const size_t maxBlocks;
    std::shared_ptr<OrbitDiskCache> disk;
    std::vector<Seed> spillBuffer;
    struct Request{Frame frame;Reproject camera;SampleDomain domain;ImageSettings image;uint64_t epoch,view;int maxIter;bool adaptive;
        std::shared_ptr<const OrbitSamplingView> samplingView;};
    Request request;
    mutable std::mutex mutex;
    std::condition_variable changed;
    CacheSnapshot cache;
    uint64_t nextId=1,retainedCandidates=0;
    bool stop=false,paused=false,finished=false,idle=false;
    GenerationBudget generationBudget;
    std::exception_ptr error;
    std::thread worker;
    bool current(const Request& r)const{return r.epoch==request.epoch && r.view==request.view;}
    void spillOverflow(const Request& r){
        OrbitBlock block;std::shared_ptr<OrbitDiskCache> targetDisk;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if(cache.hotBlocks<=maxBlocks)return;
            targetDisk=disk;
            // Candidate retention is independent of acceptance/visibility.
            // Evict contiguous oldest blocks; a freeze therefore includes
            // bounded and rejected candidates as well as admitted trajectories.
            auto victim=std::find_if(cache.blocks.begin(),cache.blocks.end(),[](const OrbitBlock& b){return bool(b.data);});
            if(victim==cache.blocks.end())return;
            block=*victim;
        }
        std::shared_ptr<ArchivedBlock> archived;
        uint64_t displaced=0;
        if(targetDisk->enabled()){
            const Seed* seeds=block.data->host.get();
            if(!seeds){
                seeds=backend.downloadBlock(*block.data,block.count,spillBuffer);
            }
            size_t slot=0;
            if(targetDisk->store(r.epoch,block.id,seeds,block.count,slot,displaced)){
                archived=std::make_shared<ArchivedBlock>();archived->file=targetDisk;archived->slot=slot;
            }
        }
        std::lock_guard<std::mutex> lock(mutex);
        auto find=[&](uint64_t id){return std::lower_bound(cache.blocks.begin(),cache.blocks.end(),id,
            [](const OrbitBlock& b,uint64_t key){return b.id<key;});};
        if(displaced){
            auto old=find(displaced);
            if(old!=cache.blocks.end() && old->id==displaced){retainedCandidates-=old->count;cache.blocks.erase(old);++cache.evicted;}
        }
        auto it=find(block.id);
        if(it==cache.blocks.end()||it->id!=block.id)return;
        if(archived){it->archive=std::move(archived);it->data.reset();}
        else{retainedCandidates-=it->count;cache.blocks.erase(it);++cache.evicted;}
        --cache.hotBlocks;
    }
    void admit(Request r,const SeedStorage& batch,unsigned n){
        if(!n)return;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if(stop || paused || request.epoch!=r.epoch)return;
        }
        // Retain the request that generated this batch. A completed old-view
        // batch is useful, but must not masquerade as the latest sampling view.
        for(unsigned first=0;first<n;){
            OrbitBlock tail;
            bool fresh=false;
            {
                std::lock_guard<std::mutex> lock(mutex);
                if(request.epoch!=r.epoch||stop||paused)return;
                // A view change seals a partial tail. Published prefixes stay
                // final even while the next sampling view starts a new block.
                fresh=cache.blocks.empty() || cache.blocks.back().id!=nextId-1 ||
                    cache.blocks.back().count==blockSize || cache.blocks.back().publicationView!=r.view;
                if(!fresh)tail=cache.blocks.back();
            }
            if(fresh){tail.id=nextId++;tail.data=backend.allocate(blockSize);tail.publicationView=r.view;
                tail.classificationEpoch=r.epoch;tail.samplingView=r.samplingView;}
            const unsigned take=std::min(n-first,blockSize-tail.count);
            backend.append(*tail.data,tail.count,batch,first,take);
            {
                std::lock_guard<std::mutex> lock(mutex);
                if(request.epoch!=r.epoch||stop||paused)return;
                if(fresh){
                    ++cache.hotBlocks;
                    tail.count=take;cache.blocks.push_back(std::move(tail));
                }else{
                    auto& b=cache.blocks.back();
                    b.count+=take;
                }
                cache.accepted+=take;retainedCandidates+=take;
            }
            if(fresh)spillOverflow(r);
            first+=take;
        }
    }
    void run(){
        try{
            PotentialProposal proposal;
            ImageSettings lastImage;
            uint64_t dynamics=0,view=0,first=0,emptyTrials=0;
            Storage staging;
            while(true){
                Request r;
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    idle=true;changed.notify_all();
                    changed.wait(lock,[&]{return stop||(!paused&&generationBudget.hasCredit());});
                    if(!stop&&Clock::now()<generationBudget.readyAt()){
                        changed.wait_until(lock,generationBudget.readyAt(),[&]{return stop||paused;});
                        continue;
                    }
                    idle=false;
                    if(stop)break;
                    r=request;
                    if(!generationBudget.acquire(Clock::now()))continue;
                }
                if(dynamics!=r.epoch){
                    if(r.domain==SampleDomain::Image && (!proposal.imageAtlas ||
                       lastImage.level!=r.image.level || lastImage.depthMix!=r.image.depthMix)){
                        proposal.imageAtlas=opt.imageFields->atlas(r.image.level,r.image.depthMix);
                        lastImage=r.image;
                        std::cout<<"Image sampler: "<<proposal.imageAtlas->size()<<" tiles, depth level "
                                 <<r.image.level<<", depth mix "<<r.image.depthMix<<"\n";
                    }
                    proposal.build(r.frame,r.maxIter,r.adaptive && !classicDynamics(r.frame),r.domain);
                    dynamics=r.epoch;view=r.view;emptyTrials=0;
                }else if(view!=r.view){proposal.retargetView();view=r.view;}
                // View changes never discard candidates from the retained population.
                const unsigned trials=generationBudget.batchSize();
                if(!staging)staging=backend.allocate(trials);
                const unsigned n=backend.generate(*staging,first,trials,r.frame,r.camera,r.maxIter,proposal);
                first+=trials;
                admit(r,*staging,n);
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    if(r.epoch==request.epoch){cache.trials+=trials;cache.seedCursor=first;}
                    if(current(r))cache.viewTrials+=trials;
                    emptyTrials=n?0:emptyTrials+trials;
                    if(opt.headless && (cache.accepted>=opt.seeds || emptyTrials>=4*1024*1024)){
                        finished=true;changed.notify_all();break;
                    }
                }
            }
        }catch(...){std::lock_guard<std::mutex> lock(mutex);error=std::current_exception();changed.notify_all();}
    }
    static uint64_t budget(const Options& o,const OrbitBackend& b){
        return std::min<uint64_t>(uint64_t(o.cacheMB)*1024*1024,b.cacheLimit())/sizeof(Seed);
    }
public:
    OrbitProducer(OrbitBackend& b,const Options& o,const Frame& f,const Reproject& r):
        backend(b),opt(o),blockSize(unsigned(std::min<uint64_t>(o.blockSeeds,std::min(budget(o,b),o.diskCacheMB?uint64_t(o.diskCacheMB)*1024*1024/sizeof(Seed):UINT64_MAX)))),
        maxBlocks(blockSize?budget(o,b)/blockSize:0),
        disk(std::make_shared<OrbitDiskCache>(uint64_t(o.diskCacheMB)*1024*1024,blockSize,o.cacheDir)),request{f,r,o.domain,o.image,1,1,o.maxIter,o.adaptive},
        generationBudget(b.batchSize(),blockSize,o.headless,o.generationMBs){
        if(!maxBlocks)throw std::runtime_error("Insufficient orbit cache memory");
        request.samplingView=std::make_shared<const OrbitSamplingView>(f,r);
        cache.grid=r.grid;cache.classificationLimit=o.maxIter;paused=o.noGenerate;finished=o.noGenerate || (o.headless && !o.seeds);
        if(!finished)worker=std::thread([this]{run();});
    }
    OrbitProducer(const OrbitProducer&)=delete;
    ~OrbitProducer(){
        {std::lock_guard<std::mutex> lock(mutex);stop=true;}
        changed.notify_all();if(worker.joinable())worker.join();
    }
    uint64_t capacity()const{return uint64_t(maxBlocks)*blockSize;}
    unsigned blockLength()const{return blockSize;}
    // Credit actual replay work from one completed display frame, never an
    // ever-growing cumulative counter or skipped/deferred archive records.
    void presented(uint64_t view,uint64_t replayedThisFrame){
        if(opt.headless)return;
        std::lock_guard<std::mutex> lock(mutex);
        if(view!=request.view||paused||stop)return;
        generationBudget.presented(replayedThisFrame);
        changed.notify_all();
    }
    ProducerTelemetry telemetry()const{
        std::lock_guard<std::mutex> lock(mutex);if(error)std::rethrow_exception(error);
        return {cache.epoch,cache.view,cache.seedCursor,retainedCandidates,cache.rebuilding};
    }
    CacheSnapshot snapshot()const{
        std::lock_guard<std::mutex> lock(mutex);if(error)std::rethrow_exception(error);return cache;
    }
    void waitBenchmark(){
        std::unique_lock<std::mutex> lock(mutex);changed.wait(lock,[&]{return finished||error;});
        if(error)std::rethrow_exception(error);
    }
    void pause(bool value){
        std::unique_lock<std::mutex> lock(mutex);const bool wasPaused=paused;
        if(error)std::rethrow_exception(error);
        paused=value||opt.noGenerate;
        // Pause only seals the in-flight generation batch. Classification of
        // retained candidates is lazy display work, including while frozen.
        if(paused&&wasPaused)return;
        changed.notify_all();
        if(paused)changed.wait(lock,[&]{return idle||finished||error||stop;});
        if(error)std::rethrow_exception(error);
        if(!paused)generationBudget.resume();
    }
    void aim(const Frame& f,const Reproject& r,SampleDomain domain,ImageSettings image,bool newEpoch,int maxIter=-1,int adaptive=-1){
        {
            std::lock_guard<std::mutex> lock(mutex);
            if(maxIter>=0&&maxIter!=request.maxIter){request.maxIter=maxIter;newEpoch=true;}
            if(adaptive>=0&&bool(adaptive)!=request.adaptive){request.adaptive=bool(adaptive);newEpoch=true;}
            cache.grid=r.grid;request.frame=f;request.camera=r;request.domain=domain;request.image=image;cache.view=++request.view;cache.viewTrials=0;
            cache.classificationLimit=request.maxIter;
            request.samplingView=std::make_shared<const OrbitSamplingView>(f,r);
            if(newEpoch){
                // The point and importance weight remain valid. Its stored
                // classification is tagged by epoch and refreshed only for the
                // bounded chunk actually drawn/probed under the new dynamics.
                cache.epoch=++request.epoch;disk->advanceEpoch(cache.epoch);
                cache.trials=cache.accepted=cache.evicted=0;
                generationBudget.resetEpoch();
                cache.rebuilding=false;
            }
        }
        changed.notify_all();
    }
};

enum class ProjectionMode { Preview, Refine };

// Every view replays retained candidate points under its current dynamics.
// Moving previews may fetch two small nonblocking archive chunks per advance;
// a busy archive never prevents resident work. Non-oldest priorities reserve
// one eighth of each slice for old pending candidates. Relevant starts with a
// geometric prior, then ranks bounded probes of actual post-launch orbit hits.
// Exact consumed prefixes prevent duplicate histogram contributions when the
// priority changes. Probe metadata is view-local and pruned with evicted blocks.
class Projection{
    struct Prefix{
        uint64_t id;
        unsigned consumed=0,probeHits=0,probeSamples=0,probeCount=0;
    };
    uint64_t version=0,epoch=0,loadedId=0,spareId=0,probeCursor=0;
    unsigned loadedFirst=0,loadedCount=0,spareFirst=0,spareCount=0;
    Storage loaded,spare;
    std::vector<Prefix> prefixes;
    std::vector<uint64_t> scheduledIds;
    std::vector<size_t> schedule;
    OrbitRenderOrder scheduledOrder=OrbitRenderOrder::Oldest;
    static constexpr unsigned archiveChunk=8192,archivePrefetch=512,archiveReadLimit=2;
    bool rankDirty=false;

    void prune(const CacheSnapshot& s){
        size_t live=0,kept=0;
        for(const auto& prefix:prefixes){
            while(live<s.blocks.size() && s.blocks[live].id<prefix.id)++live;
            if(live<s.blocks.size() && s.blocks[live].id==prefix.id)prefixes[kept++]=prefix;
        }
        prefixes.resize(kept);
        if(loaded){
            const auto it=std::lower_bound(s.blocks.begin(),s.blocks.end(),loadedId,
                [](const OrbitBlock& b,uint64_t id){return b.id<id;});
            if(it==s.blocks.end() || it->id!=loadedId){loaded.reset();loadedId=0;}
        }
        if(spare){
            const auto it=std::lower_bound(s.blocks.begin(),s.blocks.end(),spareId,
                [](const OrbitBlock& b,uint64_t id){return b.id<id;});
            if(it==s.blocks.end() || it->id!=spareId){spare.reset();spareId=0;}
        }
    }
    Prefix& progress(uint64_t id){
        auto it=std::lower_bound(prefixes.begin(),prefixes.end(),id,
            [](const Prefix& p,uint64_t key){return p.id<key;});
        if(it==prefixes.end() || it->id!=id)it=prefixes.insert(it,{id,0});
        return *it;
    }
    const Prefix* progressIfPresent(uint64_t id)const{
        const auto it=std::lower_bound(prefixes.begin(),prefixes.end(),id,
            [](const Prefix& p,uint64_t key){return p.id<key;});
        return it!=prefixes.end()&&it->id==id?&*it:nullptr;
    }
    unsigned consumedCount(uint64_t id)const{
        const auto p=progressIfPresent(id);return p?p->consumed:0;
    }
    void orderBlocks(const CacheSnapshot& s,const Frame& f,const Reproject& r,OrbitRenderOrder order){
        bool current=!rankDirty && order==scheduledOrder && scheduledIds.size()==s.blocks.size();
        if(current)for(size_t i=0;i<s.blocks.size();++i)if(scheduledIds[i]!=s.blocks[i].id){current=false;break;}
        if(current)return;
        rankDirty=false;
        scheduledOrder=order;scheduledIds.resize(s.blocks.size());schedule.resize(s.blocks.size());
        for(size_t i=0;i<s.blocks.size();++i){scheduledIds[i]=s.blocks[i].id;schedule[i]=i;}
        if(order==OrbitRenderOrder::Oldest)return;
        if(order==OrbitRenderOrder::Newest){std::reverse(schedule.begin(),schedule.end());return;}
        std::vector<double> distance,priority;
        if(order==OrbitRenderOrder::Relevant){
            const OrbitSamplingView target(f,r);distance.resize(s.blocks.size());priority.resize(s.blocks.size());
            for(size_t i=0;i<s.blocks.size();++i){
                const auto& view=s.blocks[i].samplingView;
                distance[i]=view?view->relevanceDistance(target):std::numeric_limits<double>::infinity();
                const auto probe=progressIfPresent(s.blocks[i].id);
                if(probe&&probe->probeSamples){
                    // A small uncertainty allowance keeps a sparse observation
                    // from declaring an entire block irrelevant forever.
                    priority[i]=(probe->probeHits+.5)/(probe->probeSamples+1.)+
                        .25/std::sqrt(probe->probeSamples+1.);
                }else{
                    // Camera distance is only a prior before a real orbit
                    // sample exists. Oldest fairness also explores distant pools.
                    priority[i]=std::isfinite(distance[i])?.5/(1.+distance[i]):.125;
                }
            }
        }
        std::stable_sort(schedule.begin(),schedule.end(),[&](size_t a,size_t b){
            if(order==OrbitRenderOrder::Relevant){
                if(priority[a]!=priority[b])return priority[a]>priority[b];
                if(distance[a]!=distance[b])return distance[a]<distance[b];
            }
            if(s.blocks[a].publicationView!=s.blocks[b].publicationView)
                return s.blocks[a].publicationView>s.blocks[b].publicationView;
            return s.blocks[a].id<s.blocks[b].id;
        });
    }
public:
    uint64_t binned=0,unavailable=0;
    void reset(OrbitBackend& backend,uint64_t view){
        backend.clear();loaded.reset();spare.reset();prefixes.clear();version=view;epoch=loadedId=spareId=0;
        scheduledIds.clear();schedule.clear();
        loadedFirst=loadedCount=spareFirst=spareCount=0;binned=unavailable=0;rankDirty=false;
        // Invalidate all measured scores, but keep the exploration cursor: a
        // continuous camera gesture must not test the same oldest blocks forever.
    }
    size_t progressBlocks()const{return prefixes.size();}
    size_t pending(const CacheSnapshot& s)const{
        if(s.view!=version || (epoch && epoch!=s.epoch))return s.size();
        size_t total=0,prefix=0;
        for(const auto& block:s.blocks){
            while(prefix<prefixes.size() && prefixes[prefix].id<block.id)++prefix;
            const unsigned done=prefix<prefixes.size() && prefixes[prefix].id==block.id?prefixes[prefix].consumed:0;
            if(done<block.count)total+=block.count-done;
        }
        return total;
    }
    unsigned advance(OrbitBackend& backend,const CacheSnapshot& s,const Frame& f,const Reproject& r,
                     unsigned budget,ProjectionMode mode=ProjectionMode::Refine,
                     OrbitRenderOrder order=OrbitRenderOrder::Oldest){
        if(s.grid!=r.grid || s.grid!=backend.grid() || !budget)return 0;
        if(version!=s.view || (epoch && epoch!=s.epoch))reset(backend,s.view);
        epoch=s.epoch;prune(s);orderBlocks(s,f,r,order);
        unsigned work=0,archiveReads=0,probes=0;
        auto probe=[&](const OrbitBlock& block,const SeedStorage& storage,unsigned count){
            if(order!=OrbitRenderOrder::Relevant||probes>=2||!count)return;
            auto& p=progress(block.id);
            const unsigned samples=std::min(16u,count);
            if(p.probeSamples>=samples || (p.probeSamples&&count<2*p.probeCount))return;
            const unsigned hits=backend.probeRetained(storage,count,samples,f,r,s.classificationLimit);
            p.probeHits=std::min(hits,samples);p.probeSamples=samples;p.probeCount=count;
            ++probes;rankDirty=true;
        };
        auto replayRange=[&](const OrbitBlock& block,const SeedStorage& storage,unsigned first,unsigned count){
            if(block.classificationEpoch==s.epoch)backend.replay(storage,first,count,f,r);
            else backend.replayRetained(storage,first,count,f,r,s.classificationLimit);
        };
        auto activateCached=[&](uint64_t id,unsigned offset){
            if(loaded&&loadedId==id&&offset>=loadedFirst&&offset-loadedFirst<loadedCount)return true;
            if(spare&&spareId==id&&offset>=spareFirst&&offset-spareFirst<spareCount){
                std::swap(loaded,spare);std::swap(loadedId,spareId);
                std::swap(loadedFirst,spareFirst);std::swap(loadedCount,spareCount);return true;
            }
            return false;
        };
        auto process=[&](size_t index,unsigned allowance){
            const auto& block=s.blocks[index];
            auto& prefix=progress(block.id);
            auto& offset=prefix.consumed;
            const unsigned stopAt=work+std::min(allowance,budget-work);
            while(offset<block.count && work<stopAt){
                if(block.data){
                    probe(block,*block.data,block.count);
                    const unsigned n=std::min(stopAt-work,block.count-offset);
                    replayRange(block,*block.data,offset,n);
                    offset+=n;work+=n;binned+=n;
                }else{
                    if(!activateCached(block.id,offset)){
                        // Reserve enough bounded I/O for both oldest fairness
                        // and the selected priority; unavailable disk access
                        // never prevents resident work in this view.
                        if(archiveReads>=archiveReadLimit)return;
                        const unsigned chunkLimit=mode==ProjectionMode::Preview?archivePrefetch:archiveChunk;
                        const unsigned count=std::min(block.count-offset,
                            std::min(chunkLimit,std::max(archivePrefetch,stopAt-work)));
                        OrbitReadStatus status;
                        auto next=block.loadRange(backend,offset,count,status,true);++archiveReads;
                        if(status==OrbitReadStatus::Deferred)return;
                        if(status==OrbitReadStatus::Retired){
                            // The producer reused this slot after the snapshot.
                            // No read or replay occurred; do not count it binned.
                            unavailable+=block.count-offset;offset=block.count;break;
                        }
                        if(loaded){
                            spare=std::move(loaded);spareId=loadedId;spareFirst=loadedFirst;spareCount=loadedCount;
                        }
                        loaded=std::move(next);
                        loadedId=block.id;loadedFirst=offset;loadedCount=count;
                    }
                    probe(block,*loaded,loadedCount);
                    const unsigned n=std::min(stopAt-work,std::min(block.count-offset,
                        loadedCount-(offset-loadedFirst)));
                    replayRange(block,*loaded,offset-loadedFirst,n);
                    offset+=n;work+=n;binned+=n;
                    if(offset-loadedFirst==loadedCount){loaded.reset();loadedId=0;}
                }
            }
        };
        if(order!=OrbitRenderOrder::Oldest){
            const unsigned reserved=std::max(1u,budget/8);
            for(size_t i=0;i<s.blocks.size()&&work<reserved;++i){
                if(consumedCount(s.blocks[i].id)<s.blocks[i].count)process(i,reserved-work);
            }
        }
        if(order==OrbitRenderOrder::Relevant){
            // Explore untested blocks in ID order independently of camera
            // proximity. Otherwise a far generating view could remain forever
            // untested even though its later orbit visits fill the current view.
            const auto next=std::upper_bound(s.blocks.begin(),s.blocks.end(),probeCursor,
                [](uint64_t id,const OrbitBlock& block){return id<block.id;});
            const size_t start=size_t(next-s.blocks.begin());
            for(size_t step=0;step<s.blocks.size()&&probes<2;++step){
                const size_t index=(start+step)%s.blocks.size();const auto& block=s.blocks[index];
                if(consumedCount(block.id)>=block.count)continue;
                const auto p=progressIfPresent(block.id);
                if(p&&p->probeSamples>=std::min(16u,block.count))continue;
                const unsigned before=probes;
                if(block.data)probe(block,*block.data,block.count);
                else if(loaded&&loadedId==block.id)probe(block,*loaded,loadedCount);
                else if(spare&&spareId==block.id)probe(block,*spare,spareCount);
                else if(archiveReads<archiveReadLimit){
                    const unsigned first=consumedCount(block.id),count=std::min(archivePrefetch,block.count-first);
                    OrbitReadStatus status;auto next=block.loadRange(backend,first,count,status,true);++archiveReads;
                    if(status==OrbitReadStatus::Ready){
                        // Keep the fairness chunk resident while testing a
                        // different cold block. Switching priority then swaps
                        // two bounded buffers without another host transfer.
                        spare=std::move(next);spareId=block.id;spareFirst=first;spareCount=count;
                        probe(block,*spare,count);
                    }else if(status==OrbitReadStatus::Retired){
                        unavailable+=block.count-first;progress(block.id).consumed=block.count;
                    }
                }
                if(probes!=before){probeCursor=block.id;break;}
            }
            // Use any remaining probe allowance for the initial geometric
            // priority. A probe never downloads a whole GPU block.
            for(size_t index:schedule){
                if(probes>=2)break;
                const auto& block=s.blocks[index];
                if(block.data&&consumedCount(block.id)<block.count)probe(block,*block.data,block.count);
            }
            orderBlocks(s,f,r,order);
        }
        for(size_t index:schedule){
            if(work==budget)break;
            if(consumedCount(s.blocks[index].id)<s.blocks[index].count)process(index,budget-work);
        }
        return work;
    }
};

#ifndef SEDONIBRUHT_NO_SDL
// Sample a white radial dot in drawable pixels. Distance 0..radius maps to
// 0..pi/2, giving full opacity at the hotspot and a smooth transparent edge.
static std::vector<uint32_t> radialCursorPixels(int radius){
    const int size=2*radius+1;
    std::vector<uint32_t> pixels(size_t(size)*size);
    constexpr int subpixels=8;
    for(int y=0;y<size;++y)for(int x=0;x<size;++x){
        double alpha=0;
        for(int j=0;j<subpixels;++j)for(int i=0;i<subpixels;++i){
            const double dx=x-radius+(i+.5)/subpixels-.5;
            const double dy=y-radius+(j+.5)/subpixels-.5;
            const double d=std::sqrt(dx*dx+dy*dy)/radius;
            if(d<1.){
                const double c=std::cos(.5*PI*d);
                alpha+=c*c;
            }
        }
        const auto a=uint32_t(std::lround(255*alpha/(subpixels*subpixels)));
        pixels[size_t(y)*size+x]=(a<<24)|0xffffffu;
    }
    pixels[size_t(radius)*size+radius]=0xffffffffu;
    return pixels;
}
class RadialCursor{
    SDL_Cursor* normal=SDL_GetCursor();
    SDL_Cursor* dot=nullptr;
    SDL_Texture* overlay=nullptr;
    int radius=0,previousVisibility=SDL_ENABLE;
    bool active=false,idleHidden=false;
    int lastX=0,lastY=0;
    Clock::time_point lastInput{};
    void leave(){
        if(!active)return;
        SDL_SetCursor(normal?normal:SDL_GetDefaultCursor());
        SDL_ShowCursor(previousVisibility);
        active=false;
    }
    void release(){
        leave();
        if(dot){SDL_FreeCursor(dot);dot=nullptr;}
        if(overlay){SDL_DestroyTexture(overlay);overlay=nullptr;}
    }
    void resize(SDL_Renderer* renderer,int r){
        release();radius=r;
        const int size=2*r+1;
        auto pixels=radialCursorPixels(r);
        auto surface=SDL_CreateRGBSurfaceWithFormatFrom(pixels.data(),size,size,32,size*4,SDL_PIXELFORMAT_ARGB8888);
        if(!surface)return;
        if(normal || SDL_GetDefaultCursor())dot=SDL_CreateColorCursor(surface,r,r);
        if(!dot){
            overlay=SDL_CreateTextureFromSurface(renderer,surface);
            if(overlay && SDL_SetTextureBlendMode(overlay,SDL_BLENDMODE_BLEND)!=0){
                SDL_DestroyTexture(overlay);overlay=nullptr;
            }
        }
        SDL_FreeSurface(surface);
    }
public:
    ~RadialCursor(){release();}
    void input(const SDL_Event& ev,Clock::time_point now=Clock::now()){
        if((ev.type==SDL_MOUSEMOTION && (ev.motion.xrel || ev.motion.yrel)) ||
           ev.type==SDL_MOUSEBUTTONDOWN || ev.type==SDL_MOUSEBUTTONUP || ev.type==SDL_MOUSEWHEEL ||
           (ev.type==SDL_WINDOWEVENT && ev.window.event==SDL_WINDOWEVENT_ENTER))
            lastInput=now;
    }
    void present(SDL_Window* window,SDL_Renderer* renderer,Clock::time_point now=Clock::now()){
        if(SDL_GetMouseFocus()!=window){leave();return;}
        int w=0,h=0,pw=0,ph=0,x=0,y=0;
        SDL_GetWindowSize(window,&w,&h);SDL_GetMouseState(&x,&y);
        if(x<0 || y<0 || x>=w || y>=h || SDL_GetRendererOutputSize(renderer,&pw,&ph)!=0 || pw<=0 || ph<=0){
            leave();return;
        }
        const double sx=double(pw)/w,sy=double(ph)/h;
        const int r=std::clamp(int(std::lround(12*std::max(sx,sy))),1,127);
        if(!active || x!=lastX || y!=lastY)lastInput=now;
        lastX=x;lastY=y;
        const bool hide=now-lastInput>=std::chrono::milliseconds(2500);
        if(r!=radius)resize(renderer,r);
        if(!active){
            previousVisibility=SDL_ShowCursor(SDL_QUERY)==SDL_DISABLE?SDL_DISABLE:SDL_ENABLE;
            if(dot)SDL_SetCursor(dot);
        }
        if(!active || hide!=idleHidden){
            active=true;
            idleHidden=hide;
            SDL_ShowCursor(hide || overlay?SDL_DISABLE:(dot?SDL_ENABLE:previousVisibility));
        }
        if(overlay && !hide){
            SDL_Rect dst{int(std::lround(x*sx))-r,int(std::lround(y*sy))-r,2*r+1,2*r+1};
            SDL_RenderCopy(renderer,overlay,nullptr,&dst);
        }
    }
};
#endif // SEDONIBRUHT_NO_SDL
// The color pass already returns these pixels to the display thread. Sample the
// same stratified points in every frame, including their immediate neighbors.
// Noise changes local contrast even when average luminance stays constant.

class ViewPresentation {
    uint64_t view=0,probeSeeds=0;
    bool showing=false,pending=false,ready=false,haveProbe=false;
    bool startupClockStarted=false;
    Clock::time_point startupStarted{};
    unsigned age=0,stableStartupProbes=0;
    FrameContrast shown{},current{},probe{};
    double refinementChange=1.;
public:
    static constexpr unsigned maxFrames=5;
    static constexpr double startupMaxSeconds=8.;
    std::vector<uint32_t> candidate;
    bool hasShown()const{return showing;}
    unsigned heldFrames()const{return age;}
    bool collecting()const{return pending && age<maxFrames;}
    // This is a sampling floor, not a claim that every pixel has been visited.
    // Requiring image-area coverage would deadlock valid thin slices and T modes.
    static uint64_t startupTarget(const GridSize& grid){
        return std::clamp<uint64_t>(grid.count,131072,4194304);
    }
    bool startupExpired(Clock::time_point now=Clock::now())const{
        return !showing && startupClockStarted &&
            std::chrono::duration<double>(now-startupStarted).count()>=startupMaxSeconds;
    }
    double startupProgress(const GridSize& grid,uint64_t binned)const{
        return showing?1.:.8*std::min(1.,double(binned)/startupTarget(grid))+
                           .1*std::min(2u,stableStartupProbes);
    }
    void invalidateColor(){
        if(showing)return;
        ready=haveProbe=false;stableStartupProbes=0;refinementChange=1.;
    }
    void clear(){*this=ViewPresentation{};}
    void direct(const FrameContrast& stats){shown=stats;showing=true;pending=ready=false;age=0;}
    void begin(uint64_t next,Clock::time_point now=Clock::now()){
        if(!startupClockStarted){startupStarted=now;startupClockStarted=true;}
        if(view==next)return;
        view=next;pending=showing;ready=haveProbe=false;refinementChange=1.;stableStartupProbes=0;
        // A new epoch or a final mouse position can supersede the pending view.
        // Its evidence expires, but neither hold deadline restarts. The initial
        // wait stays separate from pending/collecting, which throttle navigation.
    }
    bool advance(std::vector<uint32_t>& displayed,const GridSize& grid,bool recolored,
                 unsigned contributing,uint64_t binned,bool searched,bool exhausted,double responsiveness,
                 Clock::time_point now=Clock::now()){
        const auto measured=recolored?FrameContrast::measure(grid,candidate,contributing):FrameContrast{};
        if(!advanceMeasured(grid,recolored,measured,binned,searched,exhausted,responsiveness,now))return false;
        displayed.swap(candidate);return true;
    }
    bool advanceMeasured(const GridSize& grid,bool recolored,const FrameContrast& measured,
                 uint64_t binned,bool searched,bool exhausted,double responsiveness,
                 Clock::time_point now=Clock::now()){
        if(pending && age<maxFrames)++age;
        const double tolerance=.04+.96*responsiveness*responsiveness*responsiveness;
        if(recolored){
            current=measured;ready=true;
            // Only a genuinely larger replay of this same camera is evidence
            // of convergence. Audio changes and repeated recolors do not count.
            if(!showing && binned>=startupTarget(grid) &&
               (!haveProbe || (binned>=probeSeeds && binned-probeSeeds>=std::max<uint64_t>(8192,probeSeeds/4)))){
                if(haveProbe){
                    refinementChange=current.difference(probe);
                    stableStartupProbes=refinementChange<=std::min(.10,tolerance)?stableStartupProbes+1:0;
                }
                probe=current;probeSeeds=binned;haveProbe=true;
            }else if(pending && current.contributing>=64 && (!haveProbe || binned-probeSeeds>=std::max<uint64_t>(256,probeSeeds/4))){
                if(haveProbe)refinementChange=current.difference(probe);
                probe=current;probeSeeds=binned;haveProbe=true;
            }
        }
        if(!ready)return false;
        if(!showing){
            // A real finite/empty search is a valid image. Slow machines reveal
            // their best available frame at the deadline and continue refining;
            // a deadline is never reported as convergence. Responsiveness=1
            // retains its documented explicit immediate-display behavior.
            if(responsiveness<1. && !exhausted && !(searched && !current.contributing) &&
               !startupExpired(now) && stableStartupProbes<2)return false;
        }else if(!current.contributing && !searched && pending)return false;
        if(pending && age<maxFrames && !exhausted &&
           !(searched && !current.contributing) &&
           current.difference(shown)>tolerance && refinementChange>tolerance)return false;
        direct(current);return true;
    }
};

static void startupPresentationSelfTest(){
    auto require=[](bool ok,const char* why){if(!ok)throw std::runtime_error(std::string("Startup presentation: ")+why);};
    const GridSize grid(64,64);
    const auto start=Clock::time_point{};
    auto at=[&](double seconds){return start+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds));};
    const auto target=ViewPresentation::startupTarget(grid);
    require(target==131072 && ViewPresentation::startupTarget(GridSize(1920,1080))==2073600 &&
            ViewPresentation::startupTarget(GridSize(3840,2160))==4194304,"resolution-scaled sample floor");
    std::vector<uint32_t> displayed(grid.count,0xff000000u);
    auto update=[&](ViewPresentation& p,uint64_t binned,double seconds,unsigned contributing=4096,
                    bool searched=false,bool exhausted=false,double responsiveness=.5,bool recolored=true){
        if(recolored){
            p.candidate.assign(grid.count,0xff000000u);
            std::fill_n(p.candidate.begin(),std::min<unsigned>(contributing,grid.count),0xff808080u);
        }
        return p.advance(displayed,grid,recolored,contributing,binned,searched,exhausted,responsiveness,at(seconds));
    };
    ViewPresentation p;p.begin(1,start);
    require(!p.collecting(),"startup must not throttle camera commits");
    for(unsigned i=0;i<20;++i)require(!update(p,8192,.05*i),"sparse first frame escaped the gate");
    require(!p.hasShown() && displayed.front()==0xff000000u,"held pixels changed the displayed image");
    require(!update(p,target,1.),"sample floor alone revealed the first image");
    for(unsigned i=0;i<12;++i)require(!update(p,target,1.1+.05*i),"recolors counted as new samples");
    require(!update(p,target+target/4,2.),"one refinement was accepted as settled");
    const auto second=(target+target/4)*5/4;
    require(update(p,second,3.) && p.hasShown(),"two independent stable refinements did not reveal");

    ViewPresentation thin;thin.begin(1,start);
    require(!update(thin,target,1.,20) && !update(thin,target*5/4,2.,20) &&
             update(thin,second,3.,20),"thin valid views require an image-area quota");
    ViewPresentation filling;filling.begin(1,start);
    require(!update(filling,target,1.,1024) && !update(filling,target*5/4,2.,1280) &&
            !update(filling,second,3.,1600),"growing sparse occupancy was accepted as stable");
    ViewPresentation changed;changed.begin(1,start);
    require(!update(changed,target,1.) && !update(changed,target*5/4,2.),"changed-view setup");
    changed.begin(2,at(3.));
    require(!update(changed,second,3.),"new view reused old refinement evidence");
    require(!update(changed,second*5/4,4.),"changed-view probe setup");
    changed.invalidateColor();
    require(!update(changed,second*25/16,5.),"color change reused old refinement evidence");
    changed.begin(3,at(7.9));
    require(changed.startupExpired(at(8.)) && update(changed,1,8.,1),"navigation restarted the startup deadline");

    ViewPresentation finite;finite.begin(1,start);
    require(update(finite,12,.1,12,true,true),"frozen finite cache remained hidden");
    ViewPresentation empty;empty.begin(1,start);
    require(update(empty,0,.1,0,true,true),"empty frozen cache remained hidden");
    ViewPresentation searched;searched.begin(1,start);
    require(update(searched,65536,.5,0,true),"searched empty view remained hidden");
    ViewPresentation slow;slow.begin(1,start);
    require(!update(slow,0,8.,0,false,false,.5,false),"deadline published an incomplete color buffer");
    require(update(slow,0,8.1,0),"deadline could not release a completed sparse frame");
    ViewPresentation immediate;immediate.begin(1,start);
    require(update(immediate,1,.01,1,false,false,1.),"explicit immediate mode lost its meaning");

    // The already-visible navigation hold retains its original five-frame bound.
    p.begin(2,at(4.));
    for(unsigned i=1;i<ViewPresentation::maxFrames;++i)
        require(!update(p,8192,4.+.01*i,64),"navigation hold released too early");
    require(update(p,8192,4.1,64),"navigation hold exceeded its frame limit");
    std::cout<<"Startup presentation: full-resolution sampling, independent refinement, sparse/frozen/deadline release: PASS\n";
}

#ifndef SEDONIBRUHT_NO_SDL
// Recording is an optional, bounded consumer of displayed frames. At most one
// frame waits for encoding; a busy encoder prevents the next GPU readback.
#ifndef _WIN32
#include <spawn.h>
#include <poll.h>
#include <sys/wait.h>
#endif
// These optional counters describe requested payload and host API wall time.
// Renderer/graphics-resource/stream waits are part of that elapsed time; it is
// not a CUDA-event copy duration or a measurement of physical PCIe traffic.
// All calls/reporting are on the display thread. Disabled mode reads no clock.
class HostApiTransferStats {
    const bool enabled;
    uint64_t calls=0,requestedBytes=0,nanoseconds=0;
public:
    explicit HostApiTransferStats(bool enabled=false):enabled(enabled){}
    template<class Action> auto measure(uint64_t bytes,Action&& action)->decltype(action()){
        if(!enabled)return action();
        struct Completion {
            HostApiTransferStats& stats;uint64_t bytes;Clock::time_point began;
            ~Completion(){++stats.calls;stats.requestedBytes+=bytes;
                stats.nanoseconds+=uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-began).count());}
        } completion{*this,bytes,Clock::now()};
        return action();
    }
    std::string report(const char* label)const{
        if(!enabled||!calls)return {};
        std::ostringstream out;out<<label<<" cumulative calls="<<calls
            <<" requested_MiB="<<std::fixed<<std::setprecision(3)<<double(requestedBytes)/(1024.*1024.)
            <<" CPU_API_wall_ms="<<double(nanoseconds)/1.e6
            <<" mean_ms="<<double(nanoseconds)/(1.e6*double(calls));
        return out.str();
    }
};
class MovieRecorder{
    struct FrameRGB{int width=0,height=0;std::vector<unsigned char> data;};
    static constexpr size_t maxFrameBytes=64*1024*1024;
    std::mutex mutex;
    std::condition_variable changed;
    FrameRGB pending,staging;
    bool ready=false;
    std::atomic<bool> closing{false},failed{false};
    Clock::time_point lastCapture{};
    const std::string recordDirectory;
    std::string filename;
    std::thread worker;
    HostApiTransferStats captureTransfers;

    // Own the encoder process as well as its input. On POSIX, nonblocking pipe
    // writes have progress and shutdown deadlines; neither a stopped encoder
    // nor a child that ignores EOF can hang application shutdown indefinitely.
    class EncoderPipe{
#ifdef _WIN32
        FILE* stream=nullptr;
#else
        int input=-1;pid_t child=-1;
        bool waitExit(std::chrono::milliseconds timeout,int& status){
            const auto deadline=Clock::now()+timeout;
            for(;;){
                const auto result=::waitpid(child,&status,WNOHANG);
                if(result==child){child=-1;return true;}
                if(result<0&&errno!=EINTR){child=-1;return false;}
                if(Clock::now()>=deadline)return false;
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
        }
#endif
    public:
        explicit EncoderPipe(const std::string& command){
#ifdef _WIN32
            stream=_popen(command.c_str(),"wb");
            if(!stream)throw std::runtime_error("Cannot start FFmpeg");
#else
            const std::string shellCommand="exec "+command;
            int descriptors[2];
            if(::pipe(descriptors)!=0)throw std::system_error(errno,std::generic_category(),"create encoder pipe");
            posix_spawn_file_actions_t actions;
            const int initialized=posix_spawn_file_actions_init(&actions);
            if(initialized!=0){::close(descriptors[0]);::close(descriptors[1]);throw std::system_error(initialized,std::generic_category(),"initialize encoder process");}
            int setup=0;
            if(::fcntl(descriptors[0],F_SETFD,FD_CLOEXEC)<0||::fcntl(descriptors[1],F_SETFD,FD_CLOEXEC)<0)setup=errno;
            if(!setup)setup=posix_spawn_file_actions_adddup2(&actions,descriptors[0],STDIN_FILENO);
            if(!setup&&descriptors[0]!=STDIN_FILENO)setup=posix_spawn_file_actions_addclose(&actions,descriptors[0]);
            if(!setup)setup=posix_spawn_file_actions_addclose(&actions,descriptors[1]);
            char* argv[]={const_cast<char*>("sh"),const_cast<char*>("-c"),const_cast<char*>(shellCommand.c_str()),nullptr};
            const int spawned=setup?setup:posix_spawn(&child,"/bin/sh",&actions,nullptr,argv,::environ);
            posix_spawn_file_actions_destroy(&actions);::close(descriptors[0]);
            if(spawned!=0){::close(descriptors[1]);child=-1;throw std::system_error(spawned,std::generic_category(),"start encoder process");}
            input=descriptors[1];
            if(::fcntl(input,F_SETFL,::fcntl(input,F_GETFL,0)|O_NONBLOCK)<0){
                const int error=errno;finish();throw std::system_error(error,std::generic_category(),"configure encoder pipe");
            }
#endif
        }
        EncoderPipe(const EncoderPipe&)=delete;EncoderPipe& operator=(const EncoderPipe&)=delete;
        ~EncoderPipe(){finish();}
        bool writeAll(const void* data,size_t bytes,const std::atomic<bool>& stopping){
#ifdef _WIN32
            (void)stopping;
            return std::fwrite(data,1,bytes,stream)==bytes&&std::fflush(stream)==0;
#else
            const auto* cursor=static_cast<const unsigned char*>(data);
            auto progress=Clock::now();Clock::time_point shutdown{};
            while(bytes){
                const auto now=Clock::now();
                if(stopping.load(std::memory_order_relaxed)&&shutdown==Clock::time_point{})shutdown=now;
                if(now-progress>std::chrono::seconds(5)||(shutdown!=Clock::time_point{}&&now-shutdown>std::chrono::seconds(2)))return false;
                const auto written=::write(input,cursor,bytes);
                if(written>0){cursor+=written;bytes-=size_t(written);progress=Clock::now();continue;}
                if(written<0&&errno==EINTR)continue;
                if(written<0&&(errno==EAGAIN||errno==EWOULDBLOCK)){
                    pollfd descriptor{input,POLLOUT,0};
                    const int result=::poll(&descriptor,1,100);
                    if(result<0&&errno==EINTR)continue;
                    if(result<0||(result>0&&(descriptor.revents&(POLLERR|POLLHUP|POLLNVAL))))return false;
                    continue;
                }
                return false;
            }
            return true;
#endif
        }
        bool finish()noexcept{
#ifdef _WIN32
            if(!stream)return true;
            FILE* owned=stream;stream=nullptr;return _pclose(owned)==0;
#else
            if(input>=0){::close(input);input=-1;}
            if(child<0)return true;
            int status=0;
            if(waitExit(std::chrono::seconds(2),status))return WIFEXITED(status)&&WEXITSTATUS(status)==0;
            if(child>=0){::kill(child,SIGTERM);if(!waitExit(std::chrono::milliseconds(500),status)&&child>=0){
                ::kill(child,SIGKILL);while(::waitpid(child,&status,0)<0&&errno==EINTR){}child=-1;
            }}
            return false;
#endif
        }
    };
    void stopWithError(const char* reason)noexcept{
        const bool first=!failed.exchange(true);
        {std::lock_guard<std::mutex> lock(mutex);closing.store(true);}
        changed.notify_all();
        if(first){
            std::cerr<<"Recording stopped";
            if(!filename.empty())std::cerr<<" ("<<filename<<")";
            std::cerr<<": "<<reason<<"\n";
        }
    }
    void encode(int w,int h){
#ifndef _WIN32
        sigset_t signals;sigemptyset(&signals);sigaddset(&signals,SIGPIPE);
        const int blocked=pthread_sigmask(SIG_BLOCK,&signals,nullptr);
        if(blocked!=0)throw std::system_error(blocked,std::generic_category(),"block encoder SIGPIPE");
#endif
        const auto width=std::to_string(w),height=std::to_string(h);
        const std::string command=
            "ffmpeg -hide_banner -loglevel error -filter_threads 2 -nostdin -y -probesize 32 -analyzeduration 0 "
            "-use_wallclock_as_timestamps 1 -f image2pipe -framerate 20 -c:v ppm -i pipe:0 -an "
            "-vf \"scale="+width+":"+height+":force_original_aspect_ratio=decrease:force_divisible_by=2,"
            "pad="+width+":"+height+":(ow-iw)/2:(oh-ih)/2,setsar=1\" "
            "-c:v libx264 -preset ultrafast -tune zerolatency -crf 18 -threads 4 -pix_fmt yuv420p "
            "-fps_mode vfr -g 20 -cluster_time_limit 500 -flush_packets 1 -f matroska "+storage_paths::shellArgument(filename);
        EncoderPipe pipe(command);bool ok=true;FrameRGB frame;
        while(ok){
            {
                std::unique_lock<std::mutex> lock(mutex);
                changed.wait(lock,[&]{return ready||closing.load();});
                if(!ready)break;
                std::swap(frame,pending);ready=false;
            }
            const auto header="P6\n"+std::to_string(frame.width)+" "+std::to_string(frame.height)+"\n255\n";
            ok=pipe.writeAll(header.data(),header.size(),closing)&&pipe.writeAll(frame.data.data(),frame.data.size(),closing);
        }
        const bool exited=pipe.finish();
        if(!ok||!exited)stopWithError("FFmpeg stopped, did not accept frames promptly, or could not finish the file. Check encoder output and free disk space.");
    }
    void removeEmptyFile()noexcept{
        if(filename.empty())return;
        std::error_code ec;
        if(std::filesystem::file_size(filename,ec)==0&&!ec)std::filesystem::remove(filename,ec);
    }
    void start(int w,int h){
        // A prepared RGB frame is already queued. Until that point there is
        // no reserved movie and no encoder waiting on an empty image stream.
        // Match the first actual capture; later resizes use the existing
        // scale/pad filter while the encoded output dimensions stay fixed.
        w=std::max(2,(w+1)&~1);h=std::max(2,(h+1)&~1);
        filename=storage_paths::reserveMovie(recordDirectory);
        try{
            worker=std::thread([this,w,h]{
                try{encode(w,h);}catch(const std::exception& e){stopWithError(e.what());}
                catch(...){stopWithError("Unexpected encoder worker failure");}
                if(failed.load())removeEmptyFile();
            });
        }catch(...){removeEmptyFile();throw;}
        std::cout<<"Recording "<<filename<<" ("<<w<<"x"<<h<<", video only)\n";
    }
public:
    bool recording()const{return !failed.load()&&!closing.load();}
    std::string transferReport()const{return captureTransfers.report("SDL_CAPTURE_RGB24");}
    MovieRecorder(SDL_Window* window,SDL_Renderer* renderer,const std::string& directory,bool transferStats=false):
        recordDirectory(directory),captureTransfers(transferStats){
        (void)window;
        int w=0,h=0;
        if(SDL_GetRendererOutputSize(renderer,&w,&h)!=0||w<=0||h<=0)throw std::runtime_error("Cannot read recording dimensions");
        if(size_t(w)>maxFrameBytes/3/size_t(h))throw std::runtime_error("Recording frame exceeds 64 MiB capture limit");
        // Construction only arms capture. A startup failure before the first
        // displayed image must not launch FFmpeg with no video stream.
    }
    ~MovieRecorder(){
        {std::lock_guard<std::mutex> lock(mutex);closing.store(true);}
        changed.notify_all();if(worker.joinable())worker.join();
    }
    void capture(SDL_Renderer* renderer,Clock::time_point now){
        // Use the same frame start as the display limiter. At 20 Hz a frame
        // that took slightly less work than its predecessor is still due.
        if(!recording()||now-lastCapture<std::chrono::milliseconds(50))return;
        {std::lock_guard<std::mutex> lock(mutex);if(ready)return;}
        try{
            int w=0,h=0;
            if(SDL_GetRendererOutputSize(renderer,&w,&h)!=0||w<=0||h<=0){stopWithError("Cannot read capture dimensions");return;}
            if(size_t(w)>maxFrameBytes/3/size_t(h)){stopWithError("Frame exceeds 64 MiB capture limit");return;}
            SDL_Rect rect{0,0,w,h};
            staging.width=w;staging.height=h;staging.data.resize(size_t(w)*size_t(h)*3);
            const auto captured=captureTransfers.measure(size_t(w)*size_t(h)*3,[&]{
                return SDL_RenderReadPixels(renderer,&rect,SDL_PIXELFORMAT_RGB24,staging.data.data(),w*3);
            });
            if(captured!=0){stopWithError(SDL_GetError());return;}
            lastCapture=now;
            {std::lock_guard<std::mutex> lock(mutex);if(closing.load())return;std::swap(pending,staging);ready=true;}
            if(!worker.joinable())start(w,h);
            changed.notify_one();
        }catch(const std::exception& e){stopWithError(e.what());}
        catch(...){stopWithError("Unexpected capture failure");}
    }
};

#endif // SEDONIBRUHT_NO_SDL
static std::unique_ptr<OrbitBackend> makeBackend(const Options& o){
    if(o.cpu)return std::make_unique<CpuBackend>(o.noSIMD);
#ifdef USE_CUDA
    if(o.cuda||(!o.opencl && o.vendor=="any")){
        try{return std::make_unique<cuda_impl::Backend>(o.transferStats);}
        catch(const std::exception& e){if(o.cuda)throw;std::cerr<<e.what()<<"\n";}
    }
#else
    if(o.cuda)throw std::runtime_error("Build this source with nvcc for --cuda");
#endif
#ifdef USE_OPENCL
    try{return std::make_unique<OpenCLBackend>(o.vendor);}
    catch(const std::exception& e){if(o.opencl||o.vendor!="any")throw;std::cerr<<e.what()<<"\n";}
#else
    if(o.opencl||o.vendor!="any")throw std::runtime_error("Build with -DUSE_OPENCL and -lOpenCL for --opencl");
#endif
    return std::make_unique<CpuBackend>(o.noSIMD);
}
// Navigation persistence. This block is inlined in the release.
// Each input event is queued with a complete parameter snapshot. The writer may
// combine pending events in one checkpoint, but never replaces one queued event
// with another. HISTORY explicitly retains the latest `historyLimit` entries;
// BOOKMARKS retains every Ctrl+D entry. A successful rename publishes one whole
// file, never a partially written snapshot. Filesystem errors remain visible.
#include <map>
#include <fstream>
#include <locale>
#include <optional>
#include <string_view>
#include <climits>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/stat.h>
#endif

namespace navigation_io {

static constexpr size_t maxSnapshotBytes=1024*1024;
static constexpr size_t maxJournalBytes=256*1024*1024;

static std::string quote(const std::string& value){
    static constexpr char hex[]="0123456789abcdef";
    std::string out;out.reserve(value.size()+2);out.push_back('"');
    for(unsigned char c:value){
        if(c=='"'||c=='\\'){out.push_back('\\');out.push_back(char(c));}
        else if(c=='\n')out+="\\n";
        else if(c=='\r')out+="\\r";
        else if(c=='\t')out+="\\t";
        else if(c<32||c==127){out+="\\x";out.push_back(hex[c>>4]);out.push_back(hex[c&15]);}
        else out.push_back(char(c));
    }
    out.push_back('"');return out;
}
static unsigned unhex(char c){
    if(c>='0'&&c<='9')return unsigned(c-'0');
    if(c>='a'&&c<='f')return unsigned(c-'a'+10);
    if(c>='A'&&c<='F')return unsigned(c-'A'+10);
    throw std::runtime_error("Invalid hexadecimal escape in navigation state");
}
static std::string unquote(const std::string& line,size_t& at){
    if(at>=line.size()||line[at++]!='"')throw std::runtime_error("Expected quoted navigation value");
    std::string out;
    while(at<line.size()){
        unsigned char c=static_cast<unsigned char>(line[at++]);
        if(c=='"')return out;
        if(c=='\\'){
            if(at==line.size())break;
            c=static_cast<unsigned char>(line[at++]);
            if(c=='n')c='\n';else if(c=='r')c='\r';else if(c=='t')c='\t';
            else if(c=='x'){
                if(at+2>line.size())break;
                c=static_cast<unsigned char>((unhex(line[at])<<4)|unhex(line[at+1]));at+=2;
            }else if(c!='"'&&c!='\\')throw std::runtime_error("Unknown navigation value escape");
        }else if(c<32||c==127)throw std::runtime_error("Unescaped control character in navigation state");
        out.push_back(char(c));
    }
    throw std::runtime_error("Truncated quoted navigation value");
}
static uint64_t unsignedNumber(const std::string& s){
    if(s.empty())throw std::runtime_error("Empty unsigned navigation value");
    uint64_t v=0;
    for(char c:s){
        if(c<'0'||c>'9'||v>(UINT64_MAX-unsigned(c-'0'))/10)
            throw std::runtime_error("Invalid unsigned navigation value");
        v=v*10+unsigned(c-'0');
    }
    return v;
}
static int64_t signedNumber(const std::string& s){
    if(s.empty())throw std::runtime_error("Empty signed navigation value");
    const bool neg=s[0]=='-';const uint64_t magnitude=unsignedNumber(neg?s.substr(1):s);
    const uint64_t limit=uint64_t(INT64_MAX)+(neg?1u:0u);
    if(magnitude>limit)throw std::runtime_error("Signed navigation value out of range");
    if(neg&&magnitude==uint64_t(INT64_MAX)+1)return INT64_MIN;
    return neg?-int64_t(magnitude):int64_t(magnitude);
}
static double realNumber(const std::string& s){
    std::istringstream in(s);in.imbue(std::locale::classic());double v=0;
    in>>std::noskipws>>v;
    if(!in||in.peek()!=std::char_traits<char>::eof()||!std::isfinite(v))
        throw std::runtime_error("Invalid finite real navigation value");
    return v;
}
static std::string realText(double value){
    if(!std::isfinite(value))throw std::runtime_error("Cannot save nonfinite navigation value");
    std::ostringstream out;out.imbue(std::locale::classic());
    out<<std::setprecision(std::numeric_limits<double>::max_digits10)<<value;return out.str();
}
static std::vector<double> vectorNumbers(const std::string& text){
    std::istringstream in(text);in.imbue(std::locale::classic());
    std::string countToken;if(!(in>>countToken))throw std::runtime_error("Missing navigation vector size");
    const auto n=unsignedNumber(countToken);
    if(n>65536)throw std::runtime_error("Navigation vector is too large");
    std::vector<double> values;values.reserve(size_t(n));
    for(uint64_t i=0;i<n;++i){std::string token;if(!(in>>token))throw std::runtime_error("Truncated navigation vector");values.push_back(realNumber(token));}
    std::string excess;if(in>>excess)throw std::runtime_error("Extra navigation vector values");
    return values;
}

class Snapshot {
    struct Value{char type;std::string text;};
    std::map<std::string,Value> fields_;
    static void validKey(const std::string& key){
        if(key.empty()||key.size()>128)throw std::runtime_error("Invalid navigation field name");
        for(unsigned char c:key)if(!((c>='a'&&c<='z')||(c>='A'&&c<='Z')||(c>='0'&&c<='9')||c=='_'||c=='.'||c=='-'||c==':'))
            throw std::runtime_error("Invalid navigation field name");
    }
    static void validValue(const Value& value){
        switch(value.type){
            case 's':break;
            case 'b':if(value.text!="0"&&value.text!="1")throw std::runtime_error("Invalid navigation boolean");break;
            case 'i':(void)signedNumber(value.text);break;
            case 'u':(void)unsignedNumber(value.text);break;
            case 'd':(void)realNumber(value.text);break;
            case 'v':(void)vectorNumbers(value.text);break;
            default:throw std::runtime_error("Unknown navigation field type");
        }
    }
    const Value& require(const std::string& key,char type)const{
        const auto it=fields_.find(key);
        if(it==fields_.end())throw std::runtime_error("Missing navigation field: "+key);
        if(it->second.type!=type)throw std::runtime_error("Wrong navigation field type: "+key);
        return it->second;
    }
    Snapshot& put(const std::string& key,char type,std::string value){
        validKey(key);fields_[key]={type,std::move(value)};return *this;
    }
public:
    bool has(const std::string& key)const{return fields_.find(key)!=fields_.end();}
    size_t size()const{return fields_.size();}
    Snapshot& set(const std::string& key,const std::string& value){return put(key,'s',value);}
    Snapshot& set(const std::string& key,const char* value){return put(key,'s',value?value:"");}
    Snapshot& set(const std::string& key,double value){return put(key,'d',realText(value));}
    Snapshot& set(const std::string& key,float value){return set(key,double(value));}
    Snapshot& set(const std::string& key,bool value){return put(key,'b',value?"1":"0");}
    template<class T,typename std::enable_if<std::is_integral<T>::value&&!std::is_same<T,bool>::value,int>::type=0>
    Snapshot& set(const std::string& key,T value){
        if constexpr(std::is_signed<T>::value)return put(key,'i',std::to_string(int64_t(value)));
        else return put(key,'u',std::to_string(uint64_t(value)));
    }
    Snapshot& setVector(const std::string& key,const double* values,size_t count){
        if(count>65536)throw std::runtime_error("Navigation vector is too large");
        std::ostringstream out;out.imbue(std::locale::classic());out<<count;
        for(size_t i=0;i<count;++i)out<<' '<<realText(values[i]);
        return put(key,'v',out.str());
    }
    Snapshot& setVector(const std::string& key,const std::vector<double>& values){return setVector(key,values.data(),values.size());}
    template<size_t N>Snapshot& setVector(const std::string& key,const std::array<double,N>& values){return setVector(key,values.data(),N);}
    std::string requireString(const std::string& key)const{return require(key,'s').text;}
    bool requireBool(const std::string& key)const{return require(key,'b').text=="1";}
    int64_t requireInt(const std::string& key)const{return signedNumber(require(key,'i').text);}
    uint64_t requireUInt(const std::string& key)const{return unsignedNumber(require(key,'u').text);}
    double requireDouble(const std::string& key)const{return realNumber(require(key,'d').text);}
    std::vector<double> getVector(const std::string& key,size_t expected=0)const{
        auto result=vectorNumbers(require(key,'v').text);
        if(expected&&result.size()!=expected)throw std::runtime_error("Wrong navigation vector size: "+key);
        return result;
    }
    std::string getString(const std::string& key,const std::string& fallback="")const{return has(key)?requireString(key):fallback;}
    bool getBool(const std::string& key,bool fallback=false)const{return has(key)?requireBool(key):fallback;}
    int64_t getInt(const std::string& key,int64_t fallback=0)const{return has(key)?requireInt(key):fallback;}
    uint64_t getUInt(const std::string& key,uint64_t fallback=0)const{return has(key)?requireUInt(key):fallback;}
    double getDouble(const std::string& key,double fallback=0)const{return has(key)?requireDouble(key):fallback;}
    std::string serialize()const{
        std::ostringstream out;out.imbue(std::locale::classic());out<<"SEDONIBRUHT_SNAPSHOT 1 "<<fields_.size()<<'\n';
        for(const auto& item:fields_)out<<item.second.type<<' '<<quote(item.first)<<' '<<quote(item.second.text)<<'\n';
        out<<"END_SNAPSHOT\n";std::string text=out.str();
        if(text.size()>maxSnapshotBytes)throw std::runtime_error("Navigation snapshot is too large");
        return text;
    }
    static Snapshot parse(const std::string& text){
        if(text.size()>maxSnapshotBytes)throw std::runtime_error("Navigation snapshot is too large");
        std::istringstream in(text);in.imbue(std::locale::classic());std::string line;
        if(!std::getline(in,line))throw std::runtime_error("Empty navigation snapshot");
        constexpr const char* prefix="SEDONIBRUHT_SNAPSHOT 1 ";
        if(line.compare(0,std::strlen(prefix),prefix)!=0)throw std::runtime_error("Unsupported navigation snapshot version");
        const uint64_t count=unsignedNumber(line.substr(std::strlen(prefix)));
        if(count>10000)throw std::runtime_error("Too many navigation fields");
        Snapshot result;
        for(uint64_t i=0;i<count;++i){
            if(!std::getline(in,line)||line.size()<5||line[1]!=' ')throw std::runtime_error("Truncated navigation snapshot");
            const char type=line[0];size_t at=2;auto key=unquote(line,at);
            if(at==line.size()||line[at++]!=' ')throw std::runtime_error("Missing navigation field value");
            auto value=unquote(line,at);if(at!=line.size())throw std::runtime_error("Trailing navigation field data");
            validKey(key);validValue({type,value});
            if(!result.fields_.emplace(std::move(key),Value{type,std::move(value)}).second)throw std::runtime_error("Duplicate navigation field");
        }
        if(!std::getline(in,line)||line!="END_SNAPSHOT"||in.peek()!=std::char_traits<char>::eof())
            throw std::runtime_error("Truncated or trailing navigation snapshot data");
        return result;
    }
};

struct Entry {
    uint64_t sequence=0;
    int64_t utcMicroseconds=0;
    std::string event,payload;
    Snapshot snapshot()const{return Snapshot::parse(payload);}
};
// A delta changes complete escaped snapshot lines. It is lossless, has no
// numeric approximation, and is used only when smaller than a full snapshot.
// The first history entry is always full, so every checkpoint is standalone.
static std::vector<std::string_view> snapshotLines(const std::string& text){
    std::vector<std::string_view> result;size_t at=0;
    while(at<text.size()){
        const auto end=text.find('\n',at);
        if(end==std::string::npos)throw std::runtime_error("Unterminated navigation snapshot line");
        result.emplace_back(text.data()+at,end+1-at);at=end+1;
    }
    return result;
}
static std::string snapshotDelta(const std::string& previous,const std::string& current){
    const auto before=snapshotLines(previous),after=snapshotLines(current);
    if(before.size()!=after.size())return {};
    std::string delta="DELTA 1 "+std::to_string(after.size())+"\n";
    for(size_t i=0;i<after.size();++i)if(before[i]!=after[i]){
        delta+=std::to_string(i);delta+=' ';delta+=std::to_string(after[i].size());delta+='\n';
        delta.append(after[i].data(),after[i].size());
        if(delta.size()>=current.size())return {};
    }
    delta+="END_DELTA\n";
    return delta.size()<current.size()?delta:std::string{};
}
static std::string applySnapshotDelta(const std::string& previous,const std::string& delta){
    const auto before=snapshotLines(previous);
    std::istringstream in(delta);in.imbue(std::locale::classic());std::string line;
    if(!std::getline(in,line)||line.compare(0,8,"DELTA 1 ")!=0||unsignedNumber(line.substr(8))!=before.size())
        throw std::runtime_error("Invalid navigation delta base");
    std::string result;result.reserve(previous.size());size_t next=0;
    while(std::getline(in,line)&&line!="END_DELTA"){
        std::istringstream row(line);std::string indexToken,sizeToken,extra;
        if(!(row>>indexToken>>sizeToken)||(row>>extra))throw std::runtime_error("Invalid navigation delta row");
        const auto index=unsignedNumber(indexToken),bytes=unsignedNumber(sizeToken);
        if(index<next||index>=before.size()||bytes==0||bytes>maxSnapshotBytes)
            throw std::runtime_error("Invalid navigation delta bounds");
        while(next<index){result.append(before[next].data(),before[next].size());++next;}
        std::string replacement(size_t(bytes),'\0');
        if(!in.read(replacement.data(),std::streamsize(bytes))||replacement.back()!='\n'||replacement.find('\n')!=replacement.size()-1)
            throw std::runtime_error("Truncated navigation delta row");
        result+=replacement;next=size_t(index)+1;
        if(result.size()>maxSnapshotBytes)throw std::runtime_error("Navigation delta expands beyond snapshot limit");
    }
    if(line!="END_DELTA"||in.peek()!=std::char_traits<char>::eof())throw std::runtime_error("Truncated or trailing navigation delta");
    while(next<before.size()){
        result.append(before[next].data(),before[next].size());++next;
        if(result.size()>maxSnapshotBytes)throw std::runtime_error("Navigation delta expands beyond snapshot limit");
    }
    return result;
}
static uint64_t checksum(const Entry& entry){
    uint64_t h=UINT64_C(14695981039346656037);
    auto add=[&](const std::string& s){for(unsigned char c:s){h^=c;h*=UINT64_C(1099511628211);}};
    add(std::to_string(entry.sequence));add(":");add(std::to_string(entry.utcMicroseconds));add(":");
    add(std::to_string(entry.event.size()));add(":");add(entry.event);add(entry.payload);return h;
}
static std::string serializeEntries(const std::deque<Entry>& entries,bool bookmarks,size_t limit){
    std::ostringstream out;out.imbue(std::locale::classic());
    out<<"SEDONIBRUHT_NAVIGATION 1 "<<(bookmarks?"BOOKMARKS":"HISTORY")<<'\n'
       <<"LIMIT "<<(bookmarks?0:limit)<<"\nCOUNT "<<entries.size()<<'\n';
    for(const auto& entry:entries){
        out<<"RECORD "<<entry.sequence<<' '<<entry.utcMicroseconds<<' '<<entry.event.size()<<' '<<entry.payload.size()<<' '
           <<std::hex<<std::setw(16)<<std::setfill('0')<<checksum(entry)<<std::dec<<std::setfill(' ')<<'\n';
        out<<entry.event<<'\n'<<entry.payload<<"END_RECORD\n";
    }
    out<<"END_NAVIGATION\n";std::string result=out.str();
    if(result.size()>maxJournalBytes)throw std::runtime_error("Navigation journal exceeds 256 MiB; existing file was preserved");
    return result;
}
struct PreparedEntry {
    Entry entry;
    std::string delta;
    uint64_t hash=0;
    PreparedEntry(Entry value,const Entry* previous):entry(std::move(value)),hash(checksum(entry)){
        if(previous)delta=snapshotDelta(previous->payload,entry.payload);
    }
};
static std::string serializeHistory(const std::deque<PreparedEntry>& entries,size_t limit){
    std::ostringstream out;out.imbue(std::locale::classic());
    out<<"SEDONIBRUHT_NAVIGATION 2 HISTORY\nLIMIT "<<limit<<"\nCOUNT "<<entries.size()<<'\n';
    bool first=true;size_t bytes=0;
    for(const auto& stored:entries){
        const auto& entry=stored.entry;const bool full=first||stored.delta.empty();
        const auto& body=full?entry.payload:stored.delta;first=false;
        bytes+=body.size()+entry.event.size()+128;
        if(bytes>maxJournalBytes)throw std::runtime_error("Navigation journal exceeds 256 MiB; existing file was preserved");
        out<<"RECORD "<<entry.sequence<<' '<<entry.utcMicroseconds<<' '<<entry.event.size()<<' '<<entry.payload.size()<<' '
           <<std::hex<<std::setw(16)<<std::setfill('0')<<stored.hash<<std::dec<<std::setfill(' ')<<' '
           <<(full?'F':'D')<<' '<<body.size()<<'\n';
        out<<entry.event<<'\n'<<body<<"END_RECORD\n";
    }
    out<<"END_NAVIGATION\n";return out.str();
}
struct ParsedEntries{bool bookmarks=false;size_t limit=0;std::deque<Entry> entries;};
static ParsedEntries parseEntries(const std::string& text){
    if(text.size()>maxJournalBytes)throw std::runtime_error("Navigation journal exceeds 256 MiB");
    std::istringstream in(text);in.imbue(std::locale::classic());std::string line;ParsedEntries result;
    if(!std::getline(in,line))throw std::runtime_error("Empty navigation journal");
    const bool deltaFormat=line=="SEDONIBRUHT_NAVIGATION 2 HISTORY";
    if(line=="SEDONIBRUHT_NAVIGATION 1 BOOKMARKS")result.bookmarks=true;
    else if(!deltaFormat&&line!="SEDONIBRUHT_NAVIGATION 1 HISTORY")throw std::runtime_error("Unsupported navigation journal version");
    if(!std::getline(in,line)||line.compare(0,6,"LIMIT ")!=0)throw std::runtime_error("Missing navigation retention limit");
    const auto limit=unsignedNumber(line.substr(6));
    if(limit>1000000||(result.bookmarks?limit!=0:limit==0))throw std::runtime_error("Invalid navigation retention limit");
    result.limit=size_t(limit);
    if(!std::getline(in,line)||line.compare(0,6,"COUNT ")!=0)throw std::runtime_error("Missing navigation entry count");
    const uint64_t count=unsignedNumber(line.substr(6));
    if(count>1000000||(!result.bookmarks&&count>limit))throw std::runtime_error("Invalid navigation entry count");
    uint64_t previous=0;size_t expandedBytes=0;
    for(uint64_t i=0;i<count;++i){
        if(!std::getline(in,line))throw std::runtime_error("Truncated navigation record");
        std::istringstream header(line);header.imbue(std::locale::classic());
        std::string tag,sequence,time,eventBytes,payloadBytes,hash,extra,encoding="F",storedBytes;
        if(!(header>>tag>>sequence>>time>>eventBytes>>payloadBytes>>hash)||tag!="RECORD")throw std::runtime_error("Invalid navigation record header");
        if(deltaFormat&&(!(header>>encoding>>storedBytes)||(encoding!="F"&&encoding!="D")))throw std::runtime_error("Invalid navigation record encoding");
        if(header>>extra)throw std::runtime_error("Invalid navigation record header");
        Entry entry;entry.sequence=unsignedNumber(sequence);entry.utcMicroseconds=signedNumber(time);
        const auto eventSize=unsignedNumber(eventBytes),payloadSize=unsignedNumber(payloadBytes);
        const auto storedSize=deltaFormat?unsignedNumber(storedBytes):payloadSize;
        if(entry.sequence<=previous||eventSize>4096||payloadSize>maxSnapshotBytes||storedSize>maxSnapshotBytes||hash.size()!=16||
           (encoding=="D"&&result.entries.empty())||(encoding=="F"&&storedSize!=payloadSize))throw std::runtime_error("Invalid navigation record bounds");
        expandedBytes+=size_t(payloadSize)+size_t(eventSize);
        if(expandedBytes>maxJournalBytes)throw std::runtime_error("Expanded navigation journal exceeds 256 MiB");
        previous=entry.sequence;uint64_t expected=0;for(char c:hash)expected=(expected<<4)|unhex(c);
        entry.event.resize(size_t(eventSize));std::string body(size_t(storedSize),'\0');
        if(!in.read(entry.event.data(),std::streamsize(eventSize))||in.get()!='\n'||!in.read(body.data(),std::streamsize(storedSize)))
            throw std::runtime_error("Truncated navigation record payload");
        entry.payload=encoding=="F"?std::move(body):applySnapshotDelta(result.entries.back().payload,body);
        if(entry.payload.size()!=payloadSize)throw std::runtime_error("Navigation delta size mismatch");
        if(!std::getline(in,line)||line!="END_RECORD"||checksum(entry)!=expected)throw std::runtime_error("Navigation record checksum or terminator mismatch");
        (void)Snapshot::parse(entry.payload);result.entries.push_back(std::move(entry));
    }
    if(!std::getline(in,line)||line!="END_NAVIGATION"||in.peek()!=std::char_traits<char>::eof())
        throw std::runtime_error("Truncated or trailing navigation journal data");
    return result;
}
// Shared replay files keep complete parameter states and their order. The
// outer header declares relative time; the inner journal retains its bounded,
// checksummed, exact delta encoding. No orbit cache or machine output paths.
struct ReplayData {
    std::deque<Entry> entries;
    size_t collapsedSessions=0,backwardClocks=0;
};
static bool sessionStartEvent(const std::string& event){
    return event=="start"||event=="restore"||event=="replay-start";
}
static ReplayData normalizeReplay(std::deque<Entry> entries,bool relative){
    if(entries.empty())throw std::runtime_error("Replay file has no parameter states");
    ReplayData result;int64_t previous=entries.front().utcMicroseconds,time=0;
    for(size_t i=0;i<entries.size();++i){
        auto& entry=entries[i];const int64_t source=entry.utcMicroseconds;
        if(relative){
            if(source<0||(i==0&&source!=0)||(i&&source<previous))
                throw std::runtime_error("Replay times must start at zero and never decrease");
            time=source;
        }else if(i){
            if(sessionStartEvent(entry.event)){++result.collapsedSessions;}
            else if(source<previous){++result.backwardClocks;}
            else{
                const uint64_t gap=uint64_t(source)-uint64_t(previous);
                if(gap>uint64_t(INT64_MAX-time))throw std::runtime_error("Replay duration exceeds supported range");
                time+=int64_t(gap);
            }
        }
        previous=source;entry.utcMicroseconds=time;
    }
    result.entries=std::move(entries);return result;
}
static ReplayData parseReplay(const std::string& bytes){
    constexpr const char* header="SEDONIBRUHT_REPLAY 1\n";
    const bool relative=bytes.compare(0,std::strlen(header),header)==0;
    auto parsed=parseEntries(relative?bytes.substr(std::strlen(header)):bytes);
    if(relative&&parsed.bookmarks)throw std::runtime_error("Replay payload must be a history timeline");
    return normalizeReplay(std::move(parsed.entries),relative);
}
static std::string serializeReplay(const std::deque<PreparedEntry>& history){
    if(history.empty())throw std::runtime_error("There is no recent navigation to export");
    // Export the current run's retained tail. The first retained state is full,
    // even when the original beginning has aged out of the recovery window.
    size_t first=0;
    for(size_t i=0;i<history.size();++i)if(sessionStartEvent(history[i].entry.event))first=i;
    std::deque<Entry> entries;
    for(size_t i=first;i<history.size();++i){
        auto entry=history[i].entry;auto state=entry.snapshot();
        for(const char* key:{"options.cacheDir","options.recordDir","options.historyPath","options.bookmarkPath"})
            if(state.has(key))state.set(key,"");
        entry.payload=state.serialize();entries.push_back(std::move(entry));
    }
    auto normalized=normalizeReplay(std::move(entries),false);
    std::deque<PreparedEntry> prepared;
    for(auto& entry:normalized.entries)prepared.emplace_back(std::move(entry),prepared.empty()?nullptr:&prepared.back().entry);
    return std::string("SEDONIBRUHT_REPLAY 1\n")+serializeHistory(prepared,std::max<size_t>(1,prepared.size()));
}

static std::optional<std::string> readFile(const std::filesystem::path& path){
    std::error_code ec;const bool exists=std::filesystem::exists(path,ec);
    if(ec)throw std::runtime_error("Cannot inspect navigation file: "+path.u8string()+": "+ec.message());
    if(!exists)return std::nullopt;
    if(!std::filesystem::is_regular_file(path,ec)||ec)throw std::runtime_error("Navigation path is not a regular file: "+path.u8string());
    // Size and bytes come from the same open file. A concurrent atomic rename
    // may replace the pathname, but cannot mix two checkpoint versions here.
    std::ifstream in(path,std::ios::binary|std::ios::ate);
    const auto end=in.tellg();
    if(!in||end<0||uint64_t(end)>maxJournalBytes)throw std::runtime_error("Cannot read navigation file size: "+path.u8string());
    const auto bytes=size_t(end);in.seekg(0,std::ios::beg);std::string text(bytes,'\0');
    if(!in||!in.read(text.data(),std::streamsize(bytes))||in.peek()!=std::char_traits<char>::eof())
        throw std::runtime_error("Cannot read complete navigation file: "+path.u8string());
    return text;
}
static void atomicWrite(const std::filesystem::path& target,const std::string& data){
    static std::atomic<uint64_t> counter{0};
    const auto parent=target.has_parent_path()?target.parent_path():std::filesystem::path(".");
    std::filesystem::path temp;
#ifdef _WIN32
    HANDLE file=INVALID_HANDLE_VALUE;
    for(int tries=0;tries<64&&file==INVALID_HANDLE_VALUE;++tries){
        temp=parent/(target.filename().wstring()+L".tmp."+std::to_wstring(GetCurrentProcessId())+L"."+std::to_wstring(++counter));
        file=CreateFileW(temp.c_str(),GENERIC_WRITE,0,nullptr,CREATE_NEW,FILE_ATTRIBUTE_NORMAL,nullptr);
        if(file==INVALID_HANDLE_VALUE&&GetLastError()!=ERROR_FILE_EXISTS&&GetLastError()!=ERROR_ALREADY_EXISTS)
            throw std::runtime_error("Cannot create navigation temporary file (Windows error "+std::to_string(GetLastError())+")");
    }
    if(file==INVALID_HANDLE_VALUE)throw std::runtime_error("Cannot reserve navigation temporary file");
    bool closed=false;
    try{
        size_t at=0;
        while(at<data.size()){
            DWORD wrote=0;const DWORD part=DWORD(std::min<size_t>(data.size()-at,UINT_MAX));
            if(!WriteFile(file,data.data()+at,part,&wrote,nullptr)||wrote==0)throw std::runtime_error("Cannot write navigation temporary file");
            at+=wrote;
        }
        if(!FlushFileBuffers(file))throw std::runtime_error("Cannot flush navigation temporary file");
        if(!CloseHandle(file)){closed=true;throw std::runtime_error("Cannot close navigation temporary file");}closed=true;
        if(!MoveFileExW(temp.c_str(),target.c_str(),MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH))
            throw std::runtime_error("Cannot publish navigation file (Windows error "+std::to_string(GetLastError())+")");
    }catch(...){if(!closed)CloseHandle(file);DeleteFileW(temp.c_str());throw;}
#else
    int fd=-1;
    for(int tries=0;tries<64&&fd<0;++tries){
        temp=parent/(target.filename().string()+".tmp."+std::to_string(static_cast<long long>(getpid()))+"."+std::to_string(++counter));
        fd=::open(temp.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC,0600);
        if(fd<0&&errno!=EEXIST)throw std::runtime_error("Cannot create navigation temporary file: "+std::string(std::strerror(errno)));
    }
    if(fd<0)throw std::runtime_error("Cannot reserve navigation temporary file");
    bool closed=false;
    try{
        size_t at=0;
        while(at<data.size()){
            const ssize_t wrote=::write(fd,data.data()+at,data.size()-at);
            if(wrote<0&&errno==EINTR)continue;
            if(wrote<=0)throw std::runtime_error("Cannot write navigation temporary file: "+std::string(std::strerror(errno)));
            at+=size_t(wrote);
        }
        if(::fsync(fd)!=0)throw std::runtime_error("Cannot flush navigation temporary file: "+std::string(std::strerror(errno)));
        const int closeResult=::close(fd);closed=true;
        if(closeResult!=0)throw std::runtime_error("Cannot close navigation temporary file: "+std::string(std::strerror(errno)));
        if(::rename(temp.c_str(),target.c_str())!=0)throw std::runtime_error("Cannot publish navigation file: "+std::string(std::strerror(errno)));
        const int directory=::open(parent.c_str(),O_RDONLY|O_DIRECTORY|O_CLOEXEC);
        if(directory<0)throw std::runtime_error("Navigation file was published, but its directory could not be opened for sync");
        const int result=::fsync(directory);const int savedErrno=errno;::close(directory);
        if(result!=0)throw std::runtime_error("Navigation file was published, but directory sync failed: "+std::string(std::strerror(savedErrno)));
    }catch(...){if(!closed)::close(fd);::unlink(temp.c_str());throw;}
#endif
}

class Journal {
    struct Pending{Entry entry;bool bookmark=false;};
    static constexpr size_t maxPendingBytes=64*1024*1024;
    std::filesystem::path historyPath_,bookmarkPath_;
    size_t historyLimit_;
    std::deque<PreparedEntry> history_;
    std::deque<Entry> bookmarks_;
    std::deque<Pending> pending_;
    struct PendingExport{std::filesystem::path path;uint64_t through=0;};
    std::deque<PendingExport> exports_;
    std::string exportStatus_;
    const int64_t timeBaseUtc_=std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    const Clock::time_point timeBaseSteady_=Clock::now();
    mutable std::mutex mutex_;
    std::condition_variable changed_,completed_;
    std::thread worker_;
    uint64_t nextSequence_=1,flushRequested_=0,flushCompleted_=0;
    size_t pendingBytes_=0,reservedBookmarkBytes_=0,historyBytes_=0;
    bool stopping_=false,urgent_=false,historyBlocked_=false,bookmarkBlocked_=false;
    bool historyDirty_=false,bookmarkDirty_=false,workerFailed_=false;
    std::string historyError_,bookmarkError_,workerError_;
    static size_t entryBytes(const Entry& e){return e.payload.size()+e.event.size()+128;}
    void load(const std::filesystem::path& path,bool bookmark){
        if(path.empty())return;
        try{
            auto bytes=readFile(path);if(!bytes)return;
            auto parsed=parseEntries(*bytes);
            if(parsed.bookmarks!=bookmark)throw std::runtime_error("Wrong navigation file kind: "+path.u8string());
            if(!parsed.entries.empty()){
                if(parsed.entries.back().sequence==UINT64_MAX)throw std::runtime_error("Navigation sequence exhausted");
                nextSequence_=std::max(nextSequence_,parsed.entries.back().sequence+1);
            }
            if(bookmark){
                for(const auto& e:parsed.entries)reservedBookmarkBytes_+=entryBytes(e);
                bookmarks_=std::move(parsed.entries);
            }else{
                while(parsed.entries.size()>historyLimit_)parsed.entries.pop_front();
                for(auto& e:parsed.entries){
                    historyBytes_+=entryBytes(e);
                    history_.emplace_back(std::move(e),history_.empty()?nullptr:&history_.back().entry);
                }
            }
        }catch(const std::exception& e){
            (bookmark?bookmarkBlocked_:historyBlocked_)=true;
            (bookmark?bookmarkError_:historyError_)=std::string(e.what())+"; existing file preserved";
        }
    }
    void work(){
        for(;;){
            std::deque<Pending> batch;std::deque<PendingExport> exports;uint64_t ticket=0;bool stop=false;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                changed_.wait(lock,[&]{return stopping_||!pending_.empty()||!exports_.empty()||flushRequested_>flushCompleted_;});
                // Bound the coalescing window, rather than postponing the
                // checkpoint again on each motion event. Every queued gesture
                // is included. Bookmarks, explicit flush, and shutdown bypass
                // this wait; all filesystem work still stays off the UI thread.
                if(!stopping_&&!urgent_&&flushRequested_==flushCompleted_)
                    changed_.wait_for(lock,std::chrono::milliseconds(100),[&]{return stopping_||urgent_||flushRequested_>flushCompleted_;});
                batch.swap(pending_);exports.swap(exports_);pendingBytes_=0;ticket=flushRequested_;stop=stopping_;
                urgent_=false;
            }
            for(auto& pending:batch){
                // Bookmark copies are retained independently of history's
                // rolling limit. Never overwrite one bookmark with another.
                if(pending.bookmark){bookmarks_.push_back(pending.entry);bookmarkDirty_=true;}
                if(!historyPath_.empty()){
                    const auto bytes=entryBytes(pending.entry);
                    if(historyBytes_+bytes>maxJournalBytes)throw std::runtime_error("Navigation history memory limit reached; unsaved entries require a smaller retention limit");
                    history_.emplace_back(std::move(pending.entry),history_.empty()?nullptr:&history_.back().entry);
                    historyBytes_+=bytes;
                    while(history_.size()>historyLimit_){historyBytes_-=entryBytes(history_.front().entry);history_.pop_front();}
                    historyDirty_=true;
                }
            }
            std::string historyError,bookmarkError;
            {
                std::lock_guard<std::mutex> lock(mutex_);historyError=historyError_;bookmarkError=bookmarkError_;
            }
            if(historyDirty_&&!historyBlocked_){
                try{atomicWrite(historyPath_,serializeHistory(history_,historyLimit_));historyDirty_=false;historyError.clear();}
                catch(const std::exception& e){historyError=e.what();}
            }
            if(bookmarkDirty_&&!bookmarkBlocked_){
                try{
                    if(bookmarkPath_.empty())throw std::runtime_error("Bookmark path is empty; bookmark remains queued in memory");
                    atomicWrite(bookmarkPath_,serializeEntries(bookmarks_,true,0));bookmarkDirty_=false;bookmarkError.clear();
                }catch(const std::exception& e){bookmarkError=e.what();}
            }
            for(const auto& request:exports){
                const auto& path=request.path;std::string status;
                try{
                    std::error_code ec;
                    if(std::filesystem::exists(path,ec)||ec)throw std::runtime_error("Replay output already exists or cannot be checked");
                    std::deque<PreparedEntry> selected;
                    for(const auto& stored:history_)if(stored.entry.sequence<=request.through)
                        selected.emplace_back(stored.entry,selected.empty()?nullptr:&selected.back().entry);
                    atomicWrite(path,serializeReplay(selected));status="REPLAY SAVED: "+path.u8string();
                }catch(const std::exception& e){status=std::string("REPLAY EXPORT: ")+e.what();}
                std::lock_guard<std::mutex> lock(mutex_);exportStatus_=std::move(status);
            }
            {
                std::lock_guard<std::mutex> lock(mutex_);
                historyError_=std::move(historyError);bookmarkError_=std::move(bookmarkError);flushCompleted_=ticket;
                completed_.notify_all();
                if(stop&&pending_.empty()&&exports_.empty())return;
            }
        }
    }
    uint64_t enqueue(const std::string& event,const Snapshot& snapshot,bool bookmark){
        if(event.size()>4096)throw std::runtime_error("Navigation event label is too long");
        Entry entry;entry.utcMicroseconds=timeBaseUtc_+std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-timeBaseSteady_).count();
        entry.event=event;entry.payload=snapshot.serialize();
        std::lock_guard<std::mutex> lock(mutex_);
        if(stopping_)throw std::runtime_error("Navigation journal has stopped");
        if(workerFailed_)throw std::runtime_error(workerError_);
        if(nextSequence_==UINT64_MAX)throw std::runtime_error("Navigation sequence exhausted");
        const auto bytes=entryBytes(entry);
        if(bookmark&&reservedBookmarkBytes_+bytes>maxJournalBytes)
            throw std::runtime_error("Bookmark capacity reached (256 MiB); use a new bookmark file. Existing bookmarks are preserved");
        // If a stalled writer has accumulated more than the retained history,
        // only records already outside its newest-historyLimit window may go.
        // Bookmarks are exempt. Recent gestures never lose their places to old
        // queued motion events, even while the filesystem is slow.
        const uint64_t cutoff=nextSequence_>historyLimit_?nextSequence_-historyLimit_:0;
        size_t reclaimable=0;
        if(pending_.size()>=historyLimit_||pendingBytes_+bytes>maxPendingBytes)
            for(const auto& item:pending_){if(item.entry.sequence>cutoff)break;if(!item.bookmark)reclaimable+=entryBytes(item.entry);}
        if(pendingBytes_-reclaimable+bytes>maxPendingBytes)
            throw std::runtime_error("Navigation writer backlog reached 64 MiB; this event was not queued. Previous queued records and bookmarks are preserved");
        entry.sequence=nextSequence_;const auto sequence=entry.sequence;
        pending_.push_back({std::move(entry),bookmark});++nextSequence_;pendingBytes_+=bytes;
        if(bookmark)reservedBookmarkBytes_+=bytes;
        if(reclaimable){
            for(auto it=pending_.begin();it!=pending_.end()&&it->entry.sequence<=cutoff;){
                if(it->bookmark)++it;else{pendingBytes_-=entryBytes(it->entry);it=pending_.erase(it);}
            }
        }
        urgent_=urgent_||bookmark;changed_.notify_one();return sequence;
    }
public:
    explicit Journal(const std::string& historyPath="sedonibruht-navigation.history",const std::string& bookmarkPath="sedonibruht-bookmarks.nav",size_t historyLimit=2048):
        historyPath_(std::filesystem::u8path(historyPath)),bookmarkPath_(std::filesystem::u8path(bookmarkPath)),historyLimit_(historyLimit){
        if(historyLimit_==0||historyLimit_>1000000)throw std::runtime_error("Invalid navigation history limit");
        if(!historyPath_.empty()&&!bookmarkPath_.empty()&&std::filesystem::absolute(historyPath_).lexically_normal()==std::filesystem::absolute(bookmarkPath_).lexically_normal())
            throw std::runtime_error("History and bookmark paths must differ");
        load(historyPath_,false);load(bookmarkPath_,true);worker_=std::thread([this]{
            try{work();}
            catch(const std::exception& e){
                std::lock_guard<std::mutex> lock(mutex_);workerFailed_=true;
                workerError_=std::string("Navigation writer stopped: ")+e.what()+"; the last published files are intact, newer events may be unsaved";
                completed_.notify_all();
            }catch(...){
                std::lock_guard<std::mutex> lock(mutex_);workerFailed_=true;
                workerError_="Navigation writer stopped unexpectedly; the last published files are intact, newer events may be unsaved";
                completed_.notify_all();
            }
        });
    }
    Journal(const Journal&)=delete;Journal& operator=(const Journal&)=delete;
    ~Journal(){
        {std::lock_guard<std::mutex> lock(mutex_);stopping_=true;changed_.notify_one();}
        if(worker_.joinable())worker_.join();
        const auto error=lastError();if(!error.empty())std::cerr<<"Navigation persistence: "<<error<<'\n';
    }
    void exportReplay(const std::filesystem::path& path){
        std::lock_guard<std::mutex> lock(mutex_);
        if(workerFailed_)throw std::runtime_error(workerError_);
        if(exports_.size()>=4)throw std::runtime_error("Replay exports are still being written");
        exports_.push_back({path,nextSequence_-1});urgent_=true;exportStatus_="REPLAY EXPORT QUEUED: "+path.u8string();changed_.notify_one();
    }
    std::string exportStatus()const{std::lock_guard<std::mutex> lock(mutex_);return exportStatus_;}
    uint64_t record(const std::string& event,const Snapshot& snapshot){return enqueue(event,snapshot,false);}
    uint64_t bookmark(const Snapshot& snapshot,const std::string& label="bookmark"){return enqueue(label,snapshot,true);}
    // Call only at a deliberate synchronization point or shutdown, never for
    // each pointer event. A failed flush is reported and can be retried.
    bool flush(){
        std::unique_lock<std::mutex> lock(mutex_);const auto ticket=++flushRequested_;changed_.notify_one();
        completed_.wait(lock,[&]{return workerFailed_||flushCompleted_>=ticket;});return !workerFailed_&&historyError_.empty()&&bookmarkError_.empty();
    }
    std::string lastError()const{
        std::lock_guard<std::mutex> lock(mutex_);
        if(workerFailed_)return workerError_;
        if(historyError_.empty())return bookmarkError_;
        if(bookmarkError_.empty())return historyError_;
        return historyError_+"; "+bookmarkError_;
    }
    static Snapshot loadLatest(const std::string& path){
        auto bytes=readFile(std::filesystem::u8path(path));if(!bytes)throw std::runtime_error("Navigation file does not exist: "+path);
        auto parsed=parseEntries(*bytes);if(parsed.entries.empty())throw std::runtime_error("Navigation file has no entries: "+path);
        return parsed.entries.back().snapshot();
    }
    // index is zero-based; -1 selects the latest bookmark. A history file may
    // be restored with loadLatest, but cannot masquerade as a bookmark file.
    static Snapshot loadBookmark(const std::string& path,int64_t index=-1){
        auto bytes=readFile(std::filesystem::u8path(path));if(!bytes)throw std::runtime_error("Bookmark file does not exist: "+path);
        auto parsed=parseEntries(*bytes);if(!parsed.bookmarks)throw std::runtime_error("Expected a bookmark file: "+path);
        if(index==-1)index=int64_t(parsed.entries.size())-1;
        if(index<0||uint64_t(index)>=parsed.entries.size())throw std::runtime_error("Bookmark index out of range");
        return parsed.entries[size_t(index)].snapshot();
    }
};
} // namespace navigation_io

// Append-only session/clip replay streams. Recovery history remains separate.
// Only a compact on-disk record index is retained during playback.
namespace navigation_stream {
using navigation_io::Entry;
using navigation_io::Snapshot;
static constexpr const char* streamHeader="SEDONIBRUHT_REPLAY 2";
static constexpr size_t checkpointInterval=256;

struct RecordIndex {
    uint64_t offset=0,checkpoint=0,sequence=0;
    int64_t time=0;
};
enum class LineResult{Complete,End,Partial};
static LineResult readLine(std::istream& in,std::string& line,size_t limit=512){
    line.clear();char c=0;
    while(in.get(c)){
        if(c=='\n')return LineResult::Complete;
        if(line.size()>=limit)throw std::runtime_error("Replay stream header exceeds its size limit");
        line.push_back(c);
    }
    if(!in.eof())throw std::runtime_error("Cannot read replay stream");
    return line.empty()?LineResult::End:LineResult::Partial;
}
struct StoredRecord{Entry entry;char encoding='F';};
// The caller has read a complete RECORD header. A partial final record is
// recoverable; complete but malformed or corrupt records are never skipped.
static bool readRecord(std::istream& in,const std::string& line,const std::string& previous,StoredRecord& result){
    std::istringstream header(line);header.imbue(std::locale::classic());
    std::string tag,seq,time,eventBytes,payloadBytes,hash,encoding,storedBytes,extra;
    if(!(header>>tag>>seq>>time>>eventBytes>>payloadBytes>>hash>>encoding>>storedBytes)||tag!="RECORD"||
       (header>>extra)||(encoding!="F"&&encoding!="D"))throw std::runtime_error("Invalid replay stream record header");
    result.entry.sequence=navigation_io::unsignedNumber(seq);result.entry.utcMicroseconds=navigation_io::signedNumber(time);
    const auto en=navigation_io::unsignedNumber(eventBytes),pn=navigation_io::unsignedNumber(payloadBytes),bn=navigation_io::unsignedNumber(storedBytes);
    if(!result.entry.sequence||result.entry.utcMicroseconds<0||en>4096||pn>navigation_io::maxSnapshotBytes||bn>navigation_io::maxSnapshotBytes||hash.size()!=16||
       (encoding=="F"&&pn!=bn)||(encoding=="D"&&previous.empty()))throw std::runtime_error("Invalid replay stream record bounds");
    uint64_t expected=0;for(char c:hash)expected=(expected<<4)|navigation_io::unhex(c);
    result.entry.event.assign(size_t(en),'\0');std::string body(size_t(bn),'\0');
    auto exact=[&](char* dst,size_t n){
        if(!n)return true;
        if(in.read(dst,std::streamsize(n)))return true;
        if(in.eof())return false;
        throw std::runtime_error("Cannot read replay stream payload");
    };
    if(!exact(result.entry.event.data(),size_t(en)))return false;
    const int delimiter=in.get();if(delimiter==std::char_traits<char>::eof()){if(in.eof())return false;throw std::runtime_error("Cannot read replay event delimiter");}
    if(delimiter!='\n')throw std::runtime_error("Invalid replay event delimiter");
    if(!exact(body.data(),size_t(bn)))return false;
    std::string end;if(readLine(in,end)!=LineResult::Complete)return false;
    if(end!="END_RECORD")throw std::runtime_error("Invalid replay stream record terminator");
    result.encoding=encoding[0];result.entry.payload=result.encoding=='F'?std::move(body):navigation_io::applySnapshotDelta(previous,body);
    if(result.entry.payload.size()!=pn||navigation_io::checksum(result.entry)!=expected)
        throw std::runtime_error("Replay stream checksum or snapshot length mismatch");
    (void)Snapshot::parse(result.entry.payload);return true;
}

class Reader {
    std::filesystem::path path_;
    std::vector<RecordIndex> index_;
    bool sealed_=false,recoveredTail_=false;
    mutable std::ifstream in_;
    mutable std::mutex mutex_;
    mutable Entry cached_;
    mutable size_t cachedIndex_=size_t(-1);
    explicit Reader(const std::filesystem::path& path):path_(path),in_(path,std::ios::binary){
        if(!in_)throw std::runtime_error("Cannot open replay stream: "+path.u8string());
        std::string line;if(readLine(in_,line)!=LineResult::Complete||line!=streamHeader)
            throw std::runtime_error("Unsupported replay stream header");
        std::string previous;uint64_t sequence=0,checkpoint=0;int64_t lastTime=0;
        for(;;){
            const auto position=in_.tellg();if(position<0)throw std::runtime_error("Cannot locate replay stream record");
            const auto state=readLine(in_,line);
            if(state!=LineResult::Complete){recoveredTail_=state==LineResult::Partial;break;}
            if(line.compare(0,11,"END_REPLAY ")==0){
                std::istringstream footer(line);std::string tag,seq,t,extra;
                if(!(footer>>tag>>seq>>t)||(footer>>extra)||navigation_io::unsignedNumber(seq)!=sequence||
                   navigation_io::signedNumber(t)!=lastTime)throw std::runtime_error("Invalid replay stream footer");
                if(in_.peek()!=std::char_traits<char>::eof())throw std::runtime_error("Trailing replay stream data");
                sealed_=true;break;
            }
            StoredRecord record;
            if(!readRecord(in_,line,previous,record)){recoveredTail_=true;break;}
            const auto& e=record.entry;
            if(sequence==UINT64_MAX||e.sequence!=sequence+1||(sequence==0&&e.utcMicroseconds!=0)||(sequence&&e.utcMicroseconds<lastTime))
                throw std::runtime_error("Replay stream states are out of order");
            if(record.encoding=='F')checkpoint=index_.size();
            index_.push_back({uint64_t(position),checkpoint,e.sequence,e.utcMicroseconds});
            previous=std::move(record.entry.payload);sequence=e.sequence;lastTime=e.utcMicroseconds;
        }
        if(index_.empty())throw std::runtime_error("Replay stream has no complete parameter state");
        in_.clear();
    }
public:
    static std::shared_ptr<Reader> open(const std::filesystem::path& path){return std::shared_ptr<Reader>(new Reader(path));}
    Reader(const Reader&)=delete;Reader& operator=(const Reader&)=delete;
    size_t size()const{return index_.size();}
    int64_t durationUs()const{return index_.back().time;}
    bool sealed()const{return sealed_;}
    bool recoveredTail()const{return recoveredTail_;}
    const std::filesystem::path& path()const{return path_;}
    // References remain valid until the next at()/forEach() on this reader.
    const Entry& at(size_t index)const{
        std::lock_guard<std::mutex> lock(mutex_);
        if(index>=index_.size())throw std::out_of_range("Replay stream state index");
        if(cachedIndex_==index)return cached_;
        const size_t first=(cachedIndex_!=size_t(-1)&&index==cachedIndex_+1)?index:size_t(index_[index].checkpoint);
        std::string previous=first==index&&cachedIndex_!=size_t(-1)&&first==cachedIndex_+1?cached_.payload:std::string{};
        for(size_t i=first;i<=index;++i){
            in_.clear();in_.seekg(std::streamoff(index_[i].offset));
            if(!in_)throw std::runtime_error("Cannot seek replay stream");
            std::string line;if(readLine(in_,line)!=LineResult::Complete)throw std::runtime_error("Replay stream changed after it was opened");
            StoredRecord record;if(!readRecord(in_,line,previous,record))throw std::runtime_error("Replay stream was truncated after it was opened");
            if(record.entry.sequence!=index_[i].sequence||record.entry.utcMicroseconds!=index_[i].time)
                throw std::runtime_error("Replay stream changed after it was indexed");
            previous=record.entry.payload;cached_=std::move(record.entry);cachedIndex_=i;
        }
        return cached_;
    }
    template<class F>void forEach(F&& callback)const{for(size_t i=0;i<size();++i)callback(at(i));}
};

static bool isStream(const std::filesystem::path& path){
    std::ifstream in(path,std::ios::binary);if(!in)throw std::runtime_error("Cannot open replay file: "+path.u8string());
    std::string line;return readLine(in,line)==LineResult::Complete&&line==streamHeader;
}
static std::string encodedRecord(const Entry& entry,const std::string& previous,bool forceFull){
    std::string delta=forceFull?std::string{}:navigation_io::snapshotDelta(previous,entry.payload);
    const bool full=delta.empty();const auto& body=full?entry.payload:delta;
    std::ostringstream out;out.imbue(std::locale::classic());
    out<<"RECORD "<<entry.sequence<<' '<<entry.utcMicroseconds<<' '<<entry.event.size()<<' '<<entry.payload.size()<<' '
       <<std::hex<<std::setw(16)<<std::setfill('0')<<navigation_io::checksum(entry)<<std::dec<<std::setfill(' ')<<' '
       <<(full?'F':'D')<<' '<<body.size()<<'\n'<<entry.event<<'\n'<<body<<"END_RECORD\n";
    return out.str();
}
static std::string datedStem(const std::string& prefix){
    static std::atomic<uint64_t> serial{0};const auto now=std::chrono::system_clock::now();
    const auto stamp=std::chrono::system_clock::to_time_t(now);std::tm date{};
#ifdef _WIN32
    if(localtime_s(&date,&stamp)!=0)throw std::runtime_error("Cannot obtain replay date");
#else
    if(!localtime_r(&stamp,&date))throw std::runtime_error("Cannot obtain replay date");
#endif
    char formatted[64];if(!std::strftime(formatted,sizeof(formatted),"%Y-%m-%d_%H-%M-%S",&date))throw std::runtime_error("Cannot format replay date");
    const auto ticks=std::chrono::duration_cast<std::chrono::microseconds>(now.time_since_epoch()).count();
    std::ostringstream out;out<<prefix<<'_'<<formatted<<'_'<<std::setw(6)<<std::setfill('0')<<((ticks%1000000+1000000)%1000000)<<'_'<<++serial;return out.str();
}

class Recorder {
    static constexpr size_t maxQueuedBytes=64*1024*1024;
    const std::string stem_;
    const Clock::time_point started_=Clock::now();
    mutable std::mutex mutex_;
    std::condition_variable changed_,completed_;
    std::thread worker_;
    std::deque<Entry> queue_;
    size_t queuedBytes_=0;
    uint64_t nextSequence_=1,flushRequested_=0,flushCompleted_=0;
    int64_t lastTime_=0;
    std::string lastPayload_,path_,status_,error_;
    bool accepting_=true,closing_=false,finished_=false,failed_=false;
    static std::string payload(const Snapshot& source){
        auto s=source;
        for(const char* key:{"options.cacheDir","options.recordDir","options.historyPath","options.bookmarkPath"})if(s.has(key))s.set(key,"");
        return s.serialize();
    }
    int64_t elapsed()const{return std::max<int64_t>(0,std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-started_).count());}
    void addLocked(int64_t time,const std::string& event,std::string bytes,bool final){
        if(failed_)throw std::runtime_error(error_);
        if(!accepting_)throw std::runtime_error("Replay recording is not active");
        if(time<lastTime_||time<0)throw std::runtime_error("Replay recording time moved backwards");
        if(event.size()>4096)throw std::runtime_error("Replay event label is too long");
        if(nextSequence_==UINT64_MAX)throw std::runtime_error("Replay recording sequence exhausted");
        const size_t cost=bytes.size()+event.size()+128;
        if(queuedBytes_+cost>maxQueuedBytes){
            // Stop visibly at the last accepted state; do not silently lose
            // gestures and later pretend that the recording is complete.
            accepting_=false;closing_=true;failed_=true;
            error_="Replay writer backlog reached 64 MiB; recording stopped before this event. The accepted prefix is preserved";
            status_="REPLAY RECORDING ERROR: "+error_;changed_.notify_one();throw std::runtime_error(error_);
        }
        Entry entry{nextSequence_++,time,event,std::move(bytes)};
        lastTime_=time;lastPayload_=entry.payload;queuedBytes_+=cost;queue_.push_back(std::move(entry));
        if(final){accepting_=false;closing_=true;status_="REPLAY SAVING: "+path_;}
        changed_.notify_one();
    }
    static void writeBytes(int fd,const std::string& bytes){
        size_t at=0;
        while(at<bytes.size()){
#ifdef _WIN32
            const int n=_write(fd,bytes.data()+at,unsigned(std::min<size_t>(bytes.size()-at,INT_MAX)));
#else
            const auto n=::write(fd,bytes.data()+at,bytes.size()-at);
#endif
            if(n<0&&errno==EINTR)continue;
            if(n<=0)throw std::runtime_error("Cannot append replay stream: "+std::string(std::strerror(errno)));
            at+=size_t(n);
        }
    }
    static void syncFile(int fd){
#ifdef _WIN32
        if(_commit(fd)!=0)throw std::runtime_error("Cannot flush replay stream: "+std::string(std::strerror(errno)));
#else
        if(::fsync(fd)!=0)throw std::runtime_error("Cannot flush replay stream: "+std::string(std::strerror(errno)));
#endif
    }
    static void closeFile(int fd){
#ifdef _WIN32
        _close(fd);
#else
        ::close(fd);
#endif
    }
    static void syncDirectory(const std::filesystem::path& path){
#ifndef _WIN32
        const auto parent=path.has_parent_path()?path.parent_path():std::filesystem::path(".");
        const int directory=::open(parent.c_str(),O_RDONLY|O_DIRECTORY|O_CLOEXEC);
        if(directory<0)throw std::runtime_error("Cannot open replay directory for sync: "+std::string(std::strerror(errno)));
        const int result=::fsync(directory),savedErrno=errno;::close(directory);
        if(result!=0)throw std::runtime_error("Cannot sync replay directory: "+std::string(std::strerror(savedErrno)));
#else
        (void)path;
#endif
    }
    void work(){
        int fd=-1;
        try{
            std::filesystem::path chosen;
            for(unsigned suffix=0;suffix<10000;++suffix){
                chosen=std::filesystem::u8path(stem_+(suffix?"-"+std::to_string(suffix):"")+".replay");
#ifdef _WIN32
                fd=_wopen(chosen.c_str(),_O_WRONLY|_O_CREAT|_O_EXCL|_O_BINARY|_O_NOINHERIT,_S_IREAD|_S_IWRITE);
#else
                fd=::open(chosen.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC,0600);
#endif
                if(fd>=0)break;
                if(errno!=EEXIST)throw std::runtime_error("Cannot create replay stream: "+std::string(std::strerror(errno)));
            }
            if(fd<0)throw std::runtime_error("Cannot reserve a unique replay filename");
            {std::lock_guard<std::mutex> lock(mutex_);path_=chosen.u8string();if(!failed_)status_=accepting_?"REPLAY RECORDING: "+path_:"REPLAY SAVING: "+path_;}
            writeBytes(fd,std::string(streamHeader)+"\n");
            std::string previous;uint64_t written=0;int64_t writtenTime=0;bool directorySynced=false;
            for(;;){
                std::deque<Entry> batch;uint64_t ticket=0;bool close=false;
                {
                    std::unique_lock<std::mutex> lock(mutex_);
                    changed_.wait(lock,[&]{return closing_||!queue_.empty()||flushRequested_>flushCompleted_;});
                    if(!closing_&&flushRequested_==flushCompleted_)
                        changed_.wait_for(lock,std::chrono::milliseconds(100),[&]{return closing_||flushRequested_>flushCompleted_;});
                    batch.swap(queue_);queuedBytes_=0;ticket=flushRequested_;close=closing_;
                }
                for(const auto& e:batch){
                    writeBytes(fd,encodedRecord(e,previous,written%checkpointInterval==0));
                    previous=e.payload;written=e.sequence;writtenTime=e.utcMicroseconds;
                }
                if(close){
                    bool failed;{std::lock_guard<std::mutex> lock(mutex_);failed=failed_;}
                    if(!failed)writeBytes(fd,"END_REPLAY "+std::to_string(written)+" "+std::to_string(writtenTime)+"\n");
                }
                syncFile(fd);
                if(!directorySynced){syncDirectory(chosen);directorySynced=true;}
                if(close){closeFile(fd);fd=-1;}
                {
                    std::lock_guard<std::mutex> lock(mutex_);flushCompleted_=ticket;
                    if(close){finished_=true;if(!failed_)status_="REPLAY SAVED: "+path_;}
                    completed_.notify_all();
                }
                if(close)return;
            }
        }catch(const std::exception& e){
            if(fd>=0)closeFile(fd);
            std::lock_guard<std::mutex> lock(mutex_);failed_=true;accepting_=false;closing_=true;finished_=true;
            error_=std::string(e.what())+"; the complete recorded prefix is preserved";status_="REPLAY RECORDING ERROR: "+error_;completed_.notify_all();
        }catch(...){
            if(fd>=0)closeFile(fd);
            std::lock_guard<std::mutex> lock(mutex_);failed_=true;accepting_=false;closing_=true;finished_=true;
            error_="Replay writer failed unexpectedly; the complete recorded prefix is preserved";status_="REPLAY RECORDING ERROR: "+error_;completed_.notify_all();
        }
    }
public:
    Recorder(const std::string& prefix,const Snapshot& initial,const std::string& startEvent="recording-start")
        :stem_(datedStem(prefix)),path_(stem_+".replay"){
        addLocked(0,startEvent,payload(initial),false);
        status_="REPLAY RECORDING: "+path_;worker_=std::thread([this]{work();});
    }
    Recorder(const Recorder&)=delete;Recorder& operator=(const Recorder&)=delete;
    ~Recorder(){
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if(accepting_){
                try{addLocked(std::max(lastTime_,elapsed()),"recording-close",lastPayload_,true);}
                catch(...){accepting_=false;closing_=true;changed_.notify_one();}
            }
        }
        if(worker_.joinable())worker_.join();
    }
    void record(const std::string& event,const Snapshot& state){recordAt(elapsed(),event,state);}
    void recordAt(int64_t time,const std::string& event,const Snapshot& state){auto bytes=payload(state);std::lock_guard<std::mutex> lock(mutex_);addLocked(time,event,std::move(bytes),false);}
    void stop(const std::string& event,const Snapshot& state){stopAt(elapsed(),event,state);}
    void stopAt(int64_t time,const std::string& event,const Snapshot& state){auto bytes=payload(state);std::lock_guard<std::mutex> lock(mutex_);addLocked(time,event,std::move(bytes),true);}
    bool active()const{std::lock_guard<std::mutex> lock(mutex_);return accepting_&&!failed_;}
    bool finished()const{std::lock_guard<std::mutex> lock(mutex_);return finished_;}
    std::string path()const{std::lock_guard<std::mutex> lock(mutex_);return path_;}
    std::string error()const{std::lock_guard<std::mutex> lock(mutex_);return error_;}
    std::string status()const{std::lock_guard<std::mutex> lock(mutex_);return status_;}
    bool flush(){
        std::unique_lock<std::mutex> lock(mutex_);if(finished_)return !failed_;
        const auto ticket=++flushRequested_;changed_.notify_one();
        completed_.wait(lock,[&]{return finished_||failed_||flushCompleted_>=ticket;});return !failed_;
    }
};
} // namespace navigation_stream


// Session capture is independent of the bounded recovery journal. Stopping a
// clip only queues its final state: the UI never joins a busy disk writer.
class SessionReplayCapture {
    using Recorder=navigation_stream::Recorder;
    std::unique_ptr<Recorder> session_,clip_;
    std::vector<std::unique_ptr<Recorder>> closing_;
    std::string status_,error_;
    void notice(const std::string& text){status_=text;std::cout<<text<<'\n';}
    void failure(const std::string& text){
        if(text.empty()||text==error_)return;
        error_=text;std::cerr<<"REPLAY RECORDING: "<<text<<'\n';
    }
    void append(Recorder* recorder,const std::string& event,const navigation_io::Snapshot& state){
        if(!recorder)return;
        if(recorder->active()){
            try{recorder->record(event,state);}catch(const std::exception& e){failure(e.what());}
        }
        failure(recorder->error());
    }
    void close(Recorder* recorder,const std::string& event,const navigation_io::Snapshot& state){
        if(!recorder)return;
        if(recorder->active()){
            try{recorder->stop(event,state);}catch(const std::exception& e){failure(e.what());}
        }
        failure(recorder->error());
    }
public:
    void start(bool enabled,const navigation_io::Snapshot& state,const std::string& event){
        if(!enabled)return;
        try{
            session_=std::make_unique<Recorder>("sedonibruht-session",state,event);
            notice("SESSION REPLAY: "+session_->path());
        }catch(const std::exception& e){failure(e.what());}
    }
    void record(const std::string& event,const navigation_io::Snapshot& state){
        append(session_.get(),event,state);append(clip_.get(),event,state);
    }
    void toggle(const navigation_io::Snapshot& state){
        poll();
        if(clip_){
            close(clip_.get(),"clip-stop",state);
            notice("CLIP SAVING: "+clip_->path());closing_.push_back(std::move(clip_));
        }else{
            try{
                clip_=std::make_unique<Recorder>("sedonibruht-clip",state,"clip-start");
                notice("CLIP RECORDING: "+clip_->path());
            }catch(const std::exception& e){failure(e.what());}
        }
    }
    void poll(){
        if(session_)failure(session_->error());
        if(clip_&&!clip_->active()){
            failure(clip_->error());closing_.push_back(std::move(clip_));
        }
        for(auto i=closing_.begin();i!=closing_.end();){
            failure((*i)->error());
            if(!(*i)->finished()){++i;continue;}
            if((*i)->error().empty())notice("CLIP SAVED: "+(*i)->path());
            i=closing_.erase(i);
        }
    }
    bool manualActive()const{return clip_&&clip_->active();}
    const std::string& status()const{return status_;}
    const std::string& error()const{return error_;}
    void finish(const navigation_io::Snapshot& state){
        close(clip_.get(),"clip-stop",state);close(session_.get(),"session-stop",state);
        if(clip_)closing_.push_back(std::move(clip_));
        for(auto& clip:closing_){clip->flush();failure(clip->error());}
        if(session_){
            session_->flush();failure(session_->error());
            if(session_->error().empty())notice("SESSION SAVED: "+session_->path());
        }
        poll();
    }
};

// Full parameter snapshots. Cached orbit bytes and live microphone samples are
// not parameters and are not embedded in a bookmark; a restored session samples
// a fresh population with the recorded numerical evaluator and camera state.
struct SessionState {
    bool frozen=false,freeQ0=false,animate=false,movieForward=true;
    bool navVisible=true,memVisible=true,audioColor=false,audioSpectrum=false,audioNotes=true;
    int colorKnob=0,unitPermutation=0,page=0,audioMode=0;
    double speed=.6,audioSlop=1.;
    std::string audioProfile;
};
static void prepareSessionDynamics(Frame& f,const Options& opt,bool frozen=false,bool preserve=false){
    // Moving sampling planes and retained populations may span all 16 axes.
    // Only a fixed, exact computational subspace gets a reduced evaluator.
    if(frozen||opt.domain==SampleDomain::CameraPotential||opt.domain==SampleDomain::Image){
        std::array<Sedenion,16> full;for(int i=0;i<16;++i)full[i]=basisUnit(i);
        prepareDynamics(f,full.data(),full.size(),preserve);
    }else prepareDynamics(f,nullptr,0,preserve);
}
static void presetDynamics(Frame& f,Reproject& r,int index){
    f.u={};
    if(index==1)f.u.v[0]=1;
    else if(index==2){f.u.v[0]=std::cos(.45);f.u.v[1]=std::sin(.45);}
    else if(index==3){f.u.v[0]=.82;f.u.v[8]=.31;f.u.v[9]=.27;f.u.v[10]=.38;}
    else if(index==5||index==7){
        f.u.v[1]=1;f.u.v[10]=1;if(index==7)f.u.v[0]=.05;
        f.q0=(basisUnit(4)-basisUnit(15))*std::sqrt(.5);
        f.axes[0]=unit(basisUnit(4)-basisUnit(15));f.axes[1]=basisUnit(0);
        int n=2;
        for(int k=0;k<16&&n<16;++k){
            auto v=basisUnit(k);
            for(int pass=0;pass<2;++pass)for(int j=0;j<n;++j)v=v-f.axes[j]*dot(v,f.axes[j]);
            if(dot(v,v)>1.e-16)f.axes[n++]=unit(v);
        }
        r.hidden.fill(0);r.view={0,0,3.2};r.depthMode=2;r.slabMode=0;
    }else if(index==6)f.u.v[8]=1;
    else{f.u.v[0]=.37905;f.u.v[1]=-.41895;f.u.v[8]=.27930;f.u.v[9]=.52868;f.u.v[10]=-.56858;}
    f.u=unit(f.u);
    syncTwistFromMultiplier(r,f.u);rebuildNavigation(f,r,f.u);
}
static navigation_io::Snapshot captureParameters(const Frame& f,const Reproject& r,const SedenionParams& p,
        const Options& o,const DrawParams& d,const SessionState& ui){
    navigation_io::Snapshot s;
    s.set("version",BRUHT_VERSION).set("build.compiler",__VERSION__).set("cache.contents_saved",false);
    auto vector=[&](const std::string& key,const Sedenion& v){s.setVector(key,v.v,16);};
    vector("frame.origin",f.c0);vector("frame.seed_x",f.e1);vector("frame.seed_y",f.e2);
    vector("frame.q0",f.q0);vector("frame.u",f.u);s.set("frame.radius2",f.bailout2);
    for(int k=0;k<16;++k)vector("camera.axis."+std::to_string(k),f.axes[k]);
    for(int k=0;k<14;++k){vector("navigation.core."+std::to_string(k),r.navigation[k]);vector("navigation.singular."+std::to_string(k),r.singularNavigation[k]);}
    s.setVector("camera.hidden",r.hidden).set("camera.x",r.view.centerU).set("camera.y",r.view.centerV).set("camera.span",r.view.span);
    s.set("camera.bank",r.bank).set("camera.depth_mode",r.depthMode).set("camera.slab_mode",r.slabMode)
        .set("camera.sigma",r.sigma).set("camera.thickness",r.thickness).set("navigation.ready",r.navigationReady);
    s.set("navigation.twist",r.twistMode).set("navigation.angle",r.twistAngle).setVector("navigation.direction",r.twistDirection);
    for(int k=0;k<3;++k)s.setVector("navigation.tangent."+std::to_string(k),r.twistTangents[k]);
    s.set("grid.width",r.grid->width).set("grid.height",r.grid->height);
    s.set("numerical.kernel",int(f.dynamics.kernel)).set("numerical.precision",int(f.dynamics.precision))
        .set("numerical.dimension",f.dynamics.dimension).set("numerical.family",f.dynamics.family)
        .set("numerical.support",f.dynamics.supportMask).set("numerical.lower_growth",f.dynamics.lowerGrowth)
        .set("numerical.full_lower_growth",f.dynamics.fullLowerGrowth).set("numerical.tensor_scale",f.dynamics.tensorScale);
    std::array<double,16> packed{};for(int k=0;k<16;++k)packed[k]=f.dynamics.u.v[k];s.setVector("numerical.packed_u",packed);
#define SAVE_P(name) s.set("parameters." #name,p.name)
    SAVE_P(parameterPlane);SAVE_P(offsetDirection);SAVE_P(viewPlane);SAVE_P(slabMode);SAVE_P(radiusIndex);
    SAVE_P(offsetMagnitude);SAVE_P(offsetReal);SAVE_P(thickness);SAVE_P(centerU);SAVE_P(centerV);
#undef SAVE_P
#define SAVE_O(name) s.set("options." #name,o.name)
    SAVE_O(seedImage);SAVE_O(depthMap);SAVE_O(depthModel);SAVE_O(invertDepth);SAVE_O(explicitDepthMix);SAVE_O(useSobel);
    SAVE_O(entropyWindow);SAVE_O(splitThreshold);SAVE_O(cpu);SAVE_O(cuda);SAVE_O(opencl);SAVE_O(noSIMD);
    SAVE_O(noGenerate);SAVE_O(adaptive);SAVE_O(record);SAVE_O(seeds);SAVE_O(active);SAVE_O(cacheMB);SAVE_O(diskCacheMB);
    SAVE_O(cacheDir);SAVE_O(recordDir);SAVE_O(blockSeeds);SAVE_O(generationMBs);SAVE_O(responsiveness);SAVE_O(maxIter);SAVE_O(frames);SAVE_O(preset);SAVE_O(vendor);
    SAVE_O(headless);SAVE_O(historyPath);SAVE_O(bookmarkPath);SAVE_O(transferStats);SAVE_O(hostDisplay);
#undef SAVE_O
    s.set("options.domain",int(o.domain)).set("options.image_level",o.image.level).set("options.image_depth_mix",o.image.depthMix)
        .set("options.render_order",int(o.renderOrder));
#define SAVE_D(name) s.set("display." #name,d.name)
    SAVE_D(exposure);SAVE_D(hue);SAVE_D(contrast);SAVE_D(time);SAVE_D(measure);SAVE_D(palette);SAVE_D(axis);
    SAVE_D(mode);SAVE_D(gate);SAVE_D(classicTone);
    SAVE_D(customMeasure);SAVE_D(customPalette);SAVE_D(customAxis);
#undef SAVE_D
    s.setVector("display.measure_params",d.measureParams).setVector("display.palette_params",d.paletteParams)
        .setVector("display.axis_weights",d.axisWeights);
#define SAVE_UI(name) s.set("session." #name,ui.name)
    SAVE_UI(frozen);SAVE_UI(freeQ0);SAVE_UI(animate);SAVE_UI(movieForward);SAVE_UI(navVisible);SAVE_UI(memVisible);
    SAVE_UI(audioColor);SAVE_UI(audioSpectrum);SAVE_UI(audioNotes);SAVE_UI(colorKnob);SAVE_UI(unitPermutation);
    SAVE_UI(page);SAVE_UI(audioMode);SAVE_UI(speed);SAVE_UI(audioSlop);SAVE_UI(audioProfile);
#undef SAVE_UI
    return s;
}
static int snapshotInt(const navigation_io::Snapshot& s,const std::string& key,int lo,int hi){
    auto x=s.requireInt(key);if(x<lo||x>hi)throw std::runtime_error("Navigation state out of range: "+key);return int(x);
}
static double snapshotReal(const navigation_io::Snapshot& s,const std::string& key,double lo,double hi){
    double x=s.requireDouble(key);if(x<lo||x>hi)throw std::runtime_error("Navigation state out of range: "+key);return x;
}
static uint64_t snapshotUInt(const navigation_io::Snapshot& s,const std::string& key,uint64_t lo,uint64_t hi){
    uint64_t x=s.requireUInt(key);if(x<lo||x>hi)throw std::runtime_error("Navigation state out of range: "+key);return x;
}
static void restoreColorRecipes(const navigation_io::Snapshot& s,DrawParams& d){
    const DrawParams defaults;
    d.customMeasure=d.customPalette=d.customAxis=false;
    d.measureParams=defaults.measureParams;d.paletteParams=defaults.paletteParams;d.axisWeights=defaults.axisWeights;
    // Older files contain no recipe fields. A partially written new recipe is
    // an error; never replace its missing coefficients with a fresh random draw.
    bool present=false;
    for(const char* key:{"display.customMeasure","display.customPalette","display.customAxis",
            "display.measure_params","display.palette_params","display.axis_weights"})present|=s.has(key);
    if(!present)return;
    d.customMeasure=s.requireBool("display.customMeasure");d.customPalette=s.requireBool("display.customPalette");
    d.customAxis=s.requireBool("display.customAxis");
    auto copy=[&](const char* key,auto& a){const auto values=s.getVector(key,a.size());std::copy(values.begin(),values.end(),a.begin());};
    copy("display.measure_params",d.measureParams);copy("display.palette_params",d.paletteParams);copy("display.axis_weights",d.axisWeights);
    constexpr double lo[]={.65,-.80,-.60,-1.50},hi[]={1.25,1.,.90,1.50};
    for(int k=0;k<4;++k)if(d.measureParams[k]<lo[k]||d.measureParams[k]>hi[k])
        throw std::runtime_error("Stored custom measure coefficient is out of range");
    if(!generatedPaletteParamsValid(d.paletteParams))throw std::runtime_error("Stored generated palette is out of range");
    double norm=0.;for(double weight:d.axisWeights)norm+=std::abs(weight);
    if(norm<1.e-12||norm>1.+1.e-10)throw std::runtime_error("Stored custom color axis must have nonzero weights with total magnitude at most one");
}
static void restoreOptions(const navigation_io::Snapshot& s,Options& o){
    const auto version=s.requireString("version");
    if(version!="2.0.0"&&version!="2.0.1"&&version!="2.0.2"&&version!="2.0.3"&&version!="2.0.4"&&version!="2.0.5"&&version!="2.0.6"&&version!="2.0.7"&&version!="2.0.8"&&version!="2.0.9"&&version!="2.0.10"&&version!="2.0.11"&&version!="2.1.0"&&version!="2.1.1"&&version!="2.1.2"&&version!="2.1.3"&&version!="2.1.4"&&version!="2.1.5"&&version!="2.1.6"&&version!="2.1.7"&&version!="2.1.8"&&version!=BRUHT_VERSION)throw std::runtime_error("This bookmark uses a different numerical version");
#define LOAD_OS(name) o.name=s.requireString("options." #name)
    LOAD_OS(seedImage);LOAD_OS(depthMap);LOAD_OS(depthModel);
#undef LOAD_OS
#define LOAD_OB(name) o.name=s.requireBool("options." #name)
    LOAD_OB(invertDepth);LOAD_OB(explicitDepthMix);LOAD_OB(useSobel);LOAD_OB(adaptive);LOAD_OB(noGenerate);LOAD_OB(noSIMD);
#undef LOAD_OB
    // Backend, device/vendor, recording, execution mode, output directories
    // and cache/generation budgets remain current command-line choices. Saved paths are
    // provenance only, so an older bookmark cannot route writes to another disk.
    // Numerical/sampling, iteration and presentation settings restore.
    o.seeds=size_t(snapshotUInt(s,"options.seeds",0,std::numeric_limits<size_t>::max()));
    o.active=size_t(snapshotUInt(s,"options.active",1,std::numeric_limits<size_t>::max()));
    // Validate stored provenance without overriding current local budgets.
    (void)snapshotUInt(s,"options.cacheMB",1,65536);
    (void)snapshotUInt(s,"options.diskCacheMB",0,1048576);
    (void)snapshotUInt(s,"options.blockSeeds",256,1048576);
    if(s.has("options.generationMBs"))(void)snapshotUInt(s,"options.generationMBs",0,4096);
    if(s.has("options.transferStats"))(void)s.requireBool("options.transferStats");
    if(s.has("options.hostDisplay"))(void)s.requireBool("options.hostDisplay");
    o.entropyWindow=snapshotInt(s,"options.entropyWindow",4,64);
    if(o.entropyWindow%2)throw std::runtime_error("Invalid stored entropy window");
    o.splitThreshold=snapshotReal(s,"options.splitThreshold",0,2);
    o.responsiveness=snapshotReal(s,"options.responsiveness",0,1);
    if(s.has("options.render_order"))o.renderOrder=OrbitRenderOrder(snapshotInt(s,"options.render_order",0,3));
    o.maxIter=snapshotInt(s,"options.maxIter",MIN_ESCAPE_STEPS,20000);
    o.frames=snapshotInt(s,"options.frames",1,std::numeric_limits<int>::max());o.preset=snapshotInt(s,"options.preset",1,8);
    o.domain=SampleDomain(snapshotInt(s,"options.domain",0,4));
    o.image.level=snapshotInt(s,"options.image_level",0,image_seed::maxLevel);
    o.image.depthMix=snapshotReal(s,"options.image_depth_mix",0,1);
}
static void restoreParameters(const navigation_io::Snapshot& s,Frame& f,Reproject& r,SedenionParams& p,
        DrawParams& d,SessionState& ui){
    auto vector=[&](const std::string& key,Sedenion& v){auto a=s.getVector(key,16);std::copy(a.begin(),a.end(),v.v);};
    vector("frame.origin",f.c0);vector("frame.seed_x",f.e1);vector("frame.seed_y",f.e2);
    vector("frame.q0",f.q0);vector("frame.u",f.u);f.bailout2=snapshotReal(s,"frame.radius2",1,1.e12);
    for(int k=0;k<16;++k)vector("camera.axis."+std::to_string(k),f.axes[k]);
    for(int k=0;k<14;++k){vector("navigation.core."+std::to_string(k),r.navigation[k]);vector("navigation.singular."+std::to_string(k),r.singularNavigation[k]);}
    auto close=[](double value,double expected){return std::isfinite(value)&&std::abs(value-expected)<=1.e-6;};
    for(int a=0;a<16;++a)for(int b=0;b<16;++b)
        if(!close(dot(f.axes[a],f.axes[b]),a==b?1.:0.))throw std::runtime_error("Stored camera frame is not orthonormal");
    auto hidden=s.getVector("camera.hidden",14);std::copy(hidden.begin(),hidden.end(),r.hidden.begin());
    r.view.centerU=s.requireDouble("camera.x");r.view.centerV=s.requireDouble("camera.y");
    r.view.span=snapshotReal(s,"camera.span",1.e-7,48);r.bank=snapshotInt(s,"camera.bank",0,3);
    r.depthMode=snapshotInt(s,"camera.depth_mode",0,2);r.slabMode=snapshotInt(s,"camera.slab_mode",0,2);
    r.sigma=snapshotReal(s,"camera.sigma",.000001,100);r.thickness=snapshotReal(s,"camera.thickness",.000001,100);
    r.navigationReady=s.requireBool("navigation.ready");r.twistMode=s.requireBool("navigation.twist");
    if(r.navigationReady){
        for(const auto* bank:{&r.navigation,&r.singularNavigation}){
            for(int a=0;a<14;++a){
                for(int screen=0;screen<2;++screen)
                    if(!close(dot((*bank)[a],f.axes[screen]),0.))throw std::runtime_error("Stored navigation frame is not transverse to the screen");
                for(int b=0;b<14;++b)
                    if(!close(dot((*bank)[a],(*bank)[b]),a==b?1.:0.))throw std::runtime_error("Stored navigation frame is not orthonormal");
            }
        }
    }
    r.twistAngle=snapshotReal(s,"navigation.angle",0,PI*.5);
    auto direction=s.getVector("navigation.direction",4);std::copy(direction.begin(),direction.end(),r.twistDirection.begin());
    for(int k=0;k<3;++k){auto a=s.getVector("navigation.tangent."+std::to_string(k),4);std::copy(a.begin(),a.end(),r.twistTangents[k].begin());}
    auto twistDot=[](const std::array<double,4>& a,const std::array<double,4>& b){double v=0;for(int i=0;i<4;++i)v+=a[i]*b[i];return v;};
    if(!close(twistDot(r.twistDirection,r.twistDirection),1.))throw std::runtime_error("Stored twist direction is not unit length");
    for(int a=0;a<3;++a){
        if(!close(twistDot(r.twistTangents[a],r.twistDirection),0.))throw std::runtime_error("Stored twist tangent is not orthogonal to its direction");
        for(int b=0;b<3;++b)
            if(!close(twistDot(r.twistTangents[a],r.twistTangents[b]),a==b?1.:0.))throw std::runtime_error("Stored twist tangent frame is not orthonormal");
    }
    if(!close(dot(f.u,f.u),1.))throw std::runtime_error("Stored multiplier is not unit length");
    constexpr uint32_t canonical=(1u<<0)|(1u<<1)|(1u<<8)|(1u<<9)|(1u<<10);
    for(int i=0;i<16;++i)if(!(canonical&(1u<<i))&&f.u.v[i]!=0.)throw std::runtime_error("Stored multiplier is outside the canonical support");
    // The sign-equivalent multiplier may have negative real part. At theta=0
    // the imaginary direction remains a valid saved navigation preference,
    // although it does not affect u until strength increases again.
    const auto expectedMultiplier=twistMultiplier(r);const double multiplierSign=f.u.v[0]<0?-1.:1.;
    for(int i=0;i<16;++i)
        if(!close(multiplierSign*f.u.v[i],expectedMultiplier.v[i]))throw std::runtime_error("Stored twist controls disagree with multiplier u");
    r.grid=std::make_shared<const GridSize>(snapshotInt(s,"grid.width",1,16384),snapshotInt(s,"grid.height",1,16384));
    f.dynamics.kernel=DynamicsKernel(snapshotInt(s,"numerical.kernel",0,2));
    f.dynamics.precision=DynamicsPrecision(snapshotInt(s,"numerical.precision",0,0));
    f.dynamics.dimension=snapshotInt(s,"numerical.dimension",2,16);
    if(f.dynamics.dimension!=2&&f.dynamics.dimension!=4&&f.dynamics.dimension!=8&&f.dynamics.dimension!=16)
        throw std::runtime_error("Invalid stored computational dimension");
    f.dynamics.family=snapshotInt(s,"numerical.family",0,3);f.dynamics.supportMask=uint32_t(snapshotUInt(s,"numerical.support",0,65535));
    f.dynamics.lowerGrowth=float(snapshotReal(s,"numerical.lower_growth",0,2));
    f.dynamics.fullLowerGrowth=float(snapshotReal(s,"numerical.full_lower_growth",0,2));
    f.dynamics.tensorScale=float(snapshotReal(s,"numerical.tensor_scale",0,2));
    auto packed=s.getVector("numerical.packed_u",16);
    for(int k=0;k<16;++k){
        if(std::abs(packed[k])>1.000001)throw std::runtime_error("Stored packed multiplier is out of range");
        f.dynamics.u.v[k]=float(packed[k]);
        if(f.dynamics.u.v[k]!=float(f.u.v[k]))throw std::runtime_error("Stored packed multiplier disagrees with u");
    }
    p.parameterPlane=snapshotInt(s,"parameters.parameterPlane",0,7);p.offsetDirection=snapshotInt(s,"parameters.offsetDirection",0,8);
    p.viewPlane=snapshotInt(s,"parameters.viewPlane",0,8);p.slabMode=snapshotInt(s,"parameters.slabMode",0,2);p.radiusIndex=snapshotInt(s,"parameters.radiusIndex",0,2);
#define LOAD_PR(name) p.name=s.requireDouble("parameters." #name)
    LOAD_PR(offsetMagnitude);LOAD_PR(offsetReal);LOAD_PR(thickness);LOAD_PR(centerU);LOAD_PR(centerV);
#undef LOAD_PR
    d.exposure=snapshotReal(s,"display.exposure",1.e-15,1.e15);d.hue=snapshotInt(s,"display.hue",0,255);
    d.contrast=snapshotInt(s,"display.contrast",0,255);d.time=snapshotInt(s,"display.time",0,255);
    d.measure=snapshotInt(s,"display.measure",0,int(std::size(measureNames))-1);d.palette=snapshotInt(s,"display.palette",0,int(std::size(palettes))-1);
    d.axis=snapshotInt(s,"display.axis",0,int(std::size(axisNames))-1);d.mode=snapshotInt(s,"display.mode",0,4);
    d.gate=s.requireBool("display.gate");d.classicTone=s.requireBool("display.classicTone");
    restoreColorRecipes(s,d);
#define LOAD_UIB(name) ui.name=s.requireBool("session." #name)
    LOAD_UIB(frozen);LOAD_UIB(freeQ0);LOAD_UIB(animate);LOAD_UIB(movieForward);LOAD_UIB(navVisible);LOAD_UIB(memVisible);
    LOAD_UIB(audioColor);LOAD_UIB(audioSpectrum);LOAD_UIB(audioNotes);
#undef LOAD_UIB
    ui.colorKnob=snapshotInt(s,"session.colorKnob",0,2);ui.unitPermutation=snapshotInt(s,"session.unitPermutation",0,2687);
    ui.page=snapshotInt(s,"session.page",0,2);ui.audioMode=snapshotInt(s,"session.audioMode",0,AUDIO_MODES-1);
    ui.speed=snapshotReal(s,"session.speed",.02,5);ui.audioSlop=snapshotReal(s,"session.audioSlop",0,100);
    ui.audioProfile=s.requireString("session.audioProfile");
}

static void stateRoundTripSelfTest(){
    Options opt;opt.preset=7;opt.cacheMB=17;opt.diskCacheMB=33;opt.active=777;opt.blockSeeds=256;opt.seeds=6543;
    opt.renderOrder=OrbitRenderOrder::Newest;
    opt.noSIMD=true;opt.noGenerate=true;opt.frames=73;opt.vendor="nvidia";opt.record=false;
    opt.historyPath="a history file.history";opt.bookmarkPath="a bookmark file.txt";
    SedenionParams p;preset(p,7);Frame f=makeFrame(p);Reproject r;
    homeCamera(7,p,f,r);presetDynamics(f,r,7);prepareSessionDynamics(f,opt,true);
    DrawParams d;SessionState ui;ui.frozen=true;r.twistMode=true;
    ColorRandom colors(208);colors.measure(d);colors.palette(d);colors.axis(d);
    const auto before=captureParameters(f,r,p,opt,d,ui);
    auto parsed=navigation_io::Snapshot::parse(before.serialize());
    Options o2;o2.cacheMB=opt.cacheMB;o2.diskCacheMB=opt.diskCacheMB;o2.blockSeeds=opt.blockSeeds;
    o2.cacheDir=opt.cacheDir;o2.recordDir=opt.recordDir;o2.cpu=opt.cpu;o2.cuda=opt.cuda;o2.opencl=opt.opencl;o2.vendor=opt.vendor;
    o2.record=opt.record;o2.headless=opt.headless;o2.historyPath=opt.historyPath;o2.bookmarkPath=opt.bookmarkPath;
    SedenionParams p2;Frame f2{};Reproject r2;DrawParams d2;SessionState u2;
    restoreOptions(parsed,o2);restoreParameters(parsed,f2,r2,p2,d2,u2);
    const auto after=captureParameters(f2,r2,p2,o2,d2,u2);
    if(before.serialize()!=after.serialize())throw std::runtime_error("Complete parameter snapshot round-trip failed");
    auto old=before;old.set("version","2.1.8");
    o2.display.setSize("1280x720");o2.display.hz=40;
    restoreOptions(old,o2);restoreParameters(old,f2,r2,p2,d2,u2);
    if(o2.display.maxWidth!=1280||o2.display.maxHeight!=720||o2.display.hz!=40)
        throw std::runtime_error("Restoring 2.1.8 changed local display choices");
    auto rejects=[&](navigation_io::Snapshot bad,bool options=false){
        bool rejected=false;
        try{if(options){Options target;restoreOptions(bad,target);}else{Frame a{};Reproject b;SedenionParams c;DrawParams d;SessionState e;restoreParameters(bad,a,b,c,d,e);}}
        catch(const std::exception&){rejected=true;}
        if(!rejected)throw std::runtime_error("Invalid stored navigation state was accepted");
    };
    auto bad=before;std::array<double,16> zero{};bad.setVector("navigation.core.0",zero);rejects(bad);
    bad=before;bad.setVector("navigation.singular.0",f.axes[0].v,16);rejects(bad);
    bad=before;bad.setVector("navigation.tangent.0",r.twistDirection);rejects(bad);
    bad=before;bad.set("navigation.angle",0.);rejects(bad);
    bad=before;bad.set("options.cacheMB",uint64_t(65537));rejects(bad,true);
    bad=before;bad.set("options.render_order",4);rejects(bad,true);
    Frame identity=f;Reproject orientation=r;identity.u=basisUnit(0);orientation.twistAngle=0;
    rotateTwistDirection(orientation,1,.37);prepareSessionDynamics(identity,opt,true);
    auto zeroStrength=captureParameters(identity,orientation,p,opt,d,ui);
    restoreParameters(zeroStrength,f2,r2,p2,d2,u2);
    if(r2.twistDirection!=orientation.twistDirection||r2.twistTangents!=orientation.twistTangents)
        throw std::runtime_error("Zero-strength twist orientation was not preserved");
    std::cout<<"Parameter snapshot round-trip, custom colors, nondefault options, frame validation, zero-strength orientation: PASS\n";
}

// Application state and commands. This layer has no cache, backend, window,
// filesystem or worker ownership. Mouse, keyboard and menu input all enter here.
struct ExplorerSession {
    Options options;
    SedenionParams geometry;
    Frame frame;
    Reproject camera;
    DrawParams drawing;
    SessionState ui;
    explicit ExplorerSession(Options configuration,const std::optional<navigation_io::Snapshot>& restored):
        options(std::move(configuration)) {
        preset(geometry,options.preset);frame=makeFrame(geometry);
        homeCamera(options.preset,geometry,frame,camera);presetDynamics(frame,camera,options.preset);
        drawing=DrawParams{};
        ui.freeQ0=options.preset==5||options.preset==7;
        ui.audioProfile=profile(AudioPreset::Tonal).name;ui.audioSlop=profile(AudioPreset::Tonal).pitchSlop;
        if(restored)restoreParameters(*restored,frame,camera,geometry,drawing,ui);
        ui.frozen=options.noGenerate||ui.frozen;
        if(options.uiPage)ui.page=options.uiPage;
        prepareSessionDynamics(frame,options,false,bool(restored));
        if(!camera.navigationReady)rebuildNavigation(frame,camera,frame.u);
    }
    navigation_io::Snapshot parameters()const {
        return captureParameters(frame,camera,geometry,options,drawing,ui);
    }
};

namespace navigation_replay {
struct Clip: navigation_io::ReplayData {
    std::shared_ptr<navigation_stream::Reader> stream;
    Clip()=default;
    Clip(navigation_io::ReplayData data):navigation_io::ReplayData(std::move(data)){}
    size_t size()const{return stream?stream->size():entries.size();}
    bool empty()const{return size()==0;}
    const navigation_io::Entry& entry(size_t index)const{return stream?stream->at(index):entries.at(index);}
    const navigation_io::Entry& front()const{return entry(0);}
    int64_t durationUs()const{return stream?stream->durationUs():entries.empty()?0:entries.back().utcMicroseconds;}
};
static constexpr double minimumRate=1./64.,maximumRate=64.;
static int64_t wallMicroseconds(){return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now().time_since_epoch()).count();}
static bool sameFile(const std::string& a,const std::string& b){
    if(a.empty()||b.empty())return false;
    std::error_code ec;
    if(std::filesystem::equivalent(std::filesystem::u8path(a),std::filesystem::u8path(b),ec)&&!ec)return true;
    ec.clear();auto aa=std::filesystem::weakly_canonical(std::filesystem::u8path(a),ec);if(ec)return false;
    ec.clear();auto bb=std::filesystem::weakly_canonical(std::filesystem::u8path(b),ec);return !ec&&aa==bb;
}
static std::string unusedLocalPath(const std::string& stem,const std::string& extension){
    static uint64_t counter=0;
    const auto stamp=std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    for(unsigned i=0;i<1000;++i){
        auto path=stem+"-"+std::to_string(stamp)+"-"+std::to_string(++counter)+extension;
        std::error_code ec;if(!std::filesystem::exists(path,ec)&&!ec)return path;
    }
    throw std::runtime_error("Could not select an unused replay output filename");
}
static void protectSource(Options& options){
    if(options.replayPath.empty())return;
    for(auto* output:{&options.historyPath,&options.bookmarkPath})if(sameFile(*output,options.replayPath)){
        *output=unusedLocalPath("sedonibruht-replay-navigation",output==&options.historyPath?".history":".bookmarks");
        std::cout<<"Replay source preserved; local navigation output: "<<*output<<'\n';
    }
}
static void restoreOptions(const navigation_io::Snapshot& snapshot,Options& target){
    Options saved=target;::restoreOptions(snapshot,saved);
    // Only numerical/sampling choices follow the tour. The recipient chooses
    // backend, cache budgets, block render order, files, recording and resolution.
    target.maxIter=saved.maxIter;target.adaptive=saved.adaptive;
    target.domain=saved.domain;target.image=saved.image;target.preset=saved.preset;
    target.responsiveness=saved.responsiveness;
    if(saved.domain==SampleDomain::Image&&target.seedImage.empty())
        throw std::runtime_error("This replay uses image sampling; supply its local --seed-image (and depth input, if used)");
    if(!target.seedImage.empty()){
        target.entropyWindow=saved.entropyWindow;target.splitThreshold=saved.splitThreshold;
        target.useSobel=saved.useSobel;target.invertDepth=saved.invertDepth;target.explicitDepthMix=saved.explicitDepthMix;
    }
}
struct State {
    Options options;
    SedenionParams geometry;
    Frame frame;
    Reproject camera;
    DrawParams drawing;
    SessionState ui;
    State(const navigation_io::Snapshot& snapshot,const Options& local):options(local){
        navigation_replay::restoreOptions(snapshot,options);
        ::restoreParameters(snapshot,frame,camera,geometry,drawing,ui);
        prepareSessionDynamics(frame,options,false,true);
    }
};
static Clip load(const std::string& path){
    if(navigation_stream::isStream(std::filesystem::u8path(path))){
        Clip clip;clip.stream=navigation_stream::Reader::open(std::filesystem::u8path(path));return clip;
    }
    const auto bytes=navigation_io::readFile(std::filesystem::u8path(path));
    if(!bytes)throw std::runtime_error("Replay file does not exist: "+path);
    return navigation_io::parseReplay(*bytes);
}
static void validate(const Clip& clip,const Options& local){
    if(clip.empty())throw std::runtime_error("Replay file has no parameter states");
    std::optional<Options> imageConfiguration;
    for(size_t index=0;index<clip.size();++index){
        const auto& entry=clip.entry(index);
        try{
            const State checked(entry.snapshot(),local);
            if(checked.options.domain==SampleDomain::Image){
                const auto& o=checked.options;
                if(imageConfiguration&&(o.entropyWindow!=imageConfiguration->entropyWindow||o.splitThreshold!=imageConfiguration->splitThreshold||
                   o.useSobel!=imageConfiguration->useSobel||o.invertDepth!=imageConfiguration->invertDepth))
                    throw std::runtime_error("Replay changes image preprocessing; split it into separate tours");
                imageConfiguration=o;
            }
        }catch(const std::exception& e){
            throw std::runtime_error("Replay state "+std::to_string(entry.sequence)+": "+e.what());
        }
    }
}
static bool equalPoint(const Sedenion& a,const Sedenion& b){return std::equal(a.v,a.v+dimension,b.v);}
static bool dynamicsChanged(const ExplorerSession& before,const State& after){
    const auto& a=before.frame;const auto& b=after.frame;
    return !equalPoint(a.c0,b.c0)||!equalPoint(a.e1,b.e1)||!equalPoint(a.e2,b.e2)||!equalPoint(a.q0,b.q0)||!equalPoint(a.u,b.u)||
        a.bailout2!=b.bailout2||a.dynamics.kernel!=b.dynamics.kernel||a.dynamics.dimension!=b.dynamics.dimension||
        before.options.domain!=after.options.domain||before.options.maxIter!=after.options.maxIter||before.options.adaptive!=after.options.adaptive||
        before.options.image.level!=after.options.image.level||before.options.image.depthMix!=after.options.image.depthMix;
}
static bool viewChanged(const ExplorerSession& before,const State& after){
    for(int k=0;k<dimension;++k)if(!equalPoint(before.frame.axes[k],after.frame.axes[k]))return true;
    const auto& a=before.camera;const auto& b=after.camera;
    return a.hidden!=b.hidden||a.view.centerU!=b.view.centerU||a.view.centerV!=b.view.centerV||a.view.span!=b.view.span||
        a.sigma!=b.sigma||a.thickness!=b.thickness||a.depthMode!=b.depthMode||a.slabMode!=b.slabMode;
}
static bool needsPopulationWarmup(bool requestedFreeze,const ProducerTelemetry& current,bool noGenerate){
    // A frozen rebuild publishes an empty prefix before its first block is
    // ready. Its retained source already exists and must never be thawed here.
    return requestedFreeze&&!current.candidates&&!current.rebuilding&&!noGenerate;
}
// Transport time is independent of render speed. Due states are consumed in
// sequence, including equal-time states; a bounded caller may fall behind but
// never skips a state or invents intermediate rotations.
class Player {
    const Clip* clip_=nullptr;
    size_t next_=1;
    bool controlling_=false,paused_=false,started_=false,held_=false;
    double rate_=1.;long double position_=0;
    int64_t anchor_=0;
public:
    explicit Player(const Clip* clip=nullptr,double rate=1.):clip_(clip),controlling_(clip&&!clip->empty()),rate_(rate){
        if(!std::isfinite(rate)||rate<minimumRate||rate>maximumRate)throw std::runtime_error("Invalid replay rate");
    }
    void start(int64_t now){if(started_)return;started_=true;anchor_=now;}
    bool started()const{return started_;}
    bool controlling()const{return controlling_;}
    bool finished()const{return clip_&&next_>=clip_->size();}
    bool paused()const{return paused_;}
    bool held()const{return held_;}
    double rate()const{return rate_;}
    int64_t durationUs()const{return clip_?clip_->durationUs():0;}
    int64_t elapsedUs()const{
        const auto duration=durationUs();
        if(position_<=0)return 0;
        if(position_>=static_cast<long double>(duration))return duration;
        return int64_t(position_);
    }
    size_t nextIndex()const{return next_;}
    void tick(int64_t now,bool hold=false){
        if(!started_){held_=hold;return;}
        const long double delta=std::max<long double>(0,(long double)now-anchor_);anchor_=now;
        if(controlling_&&!paused_&&!held_&&!finished())
            position_=std::min<long double>(durationUs(),position_+delta*rate_);
        held_=hold;
    }
    const navigation_io::Entry* due()const{
        if(!controlling_||!started_||paused_||held_||finished())return nullptr;
        const auto& entry=clip_->entry(next_);return entry.utcMicroseconds<=position_?&entry:nullptr;
    }
    void consume(){if(!due())throw std::runtime_error("No replay state is due");++next_;}
    void setRate(double value,int64_t now){
        if(!std::isfinite(value)||value<minimumRate||value>maximumRate)throw std::runtime_error("Invalid replay rate");
        tick(now,held_);rate_=value;
    }
    void togglePause(int64_t now){tick(now,held_);paused_=!paused_;}
    void takeover(){controlling_=false;}
    std::string status(bool preparing=false)const{
        if(!controlling_)return {};
        auto seconds=[](int64_t t){std::ostringstream s;s.imbue(std::locale::classic());s<<std::fixed<<std::setprecision(1)<<double(t)/1.e6;return s.str();};
        std::ostringstream speed;speed.imbue(std::locale::classic());speed<<std::setprecision(4)<<rate_;
        return std::string("REPLAY ")+((preparing||!started_)?"PREPARING ":finished()?"END ":paused_?"PAUSED ":held_?"MENU HOLD ":"PLAY ")+
            seconds(elapsedUs())+" / "+seconds(durationUs())+" S   "+speed.str()+"X";
    }
};
} // namespace navigation_replay

enum class ExplorerAction {
    None,Quit,Page,NextPage,TwistMode,TwistStrength,TwistAngle,Bank,NextBank,Freeze,Bookmark,RecordReplay,ReplayPause,ReplayRate,ReplayTakeover,
    ResetCamera,FocusQ0,CommitQ0,Preset,UnitMap,UnitSigns,
    Knob,NextKnob,Measure,Palette,ColorAxis,Exposure,Potential,OctaveGate,
    Responsiveness,NavigationHud,MemoryHud,HudPage,Animate,Depth,Speed,
    DepthMode,Sigma,Thickness,ParameterPlane,OffsetDirection,ViewPlane,
    Slab,Radius,Q0Imaginary,Q0Real,Domain,ImageDepth,
    AudioColor,AudioSpectrum,AudioNotes,AudioMode,AudioSlop,AudioProfile,
    Fullscreen,Screenshot,RenderOrder,Reverse
};
struct ExplorerCommand {
    ExplorerAction action=ExplorerAction::None;
    int argument=0;
    double amount=1;
    unsigned modifiers=0;
};
enum class MenuControl {Button,TwistStrength,TwistDirection};
// Pointer capture keeps the control's output-pixel rectangle stable until
// release. It is independent of SDL so clamp/end-point and capture behavior
// can be checked without a window or GPU. A menu drag never becomes a view drag.
struct ControlCapture {
    MenuControl control=MenuControl::Button;
    int button=0,page=0,x=0,y=0,width=1,height=1,lastX=0,lastY=0;
    bool centerScrub=false;
    int strengthStartX=0;double strengthAnchor=0,strengthGain=1;
    bool active()const{return button!=0;}
    void cancel(){button=0;control=MenuControl::Button;}
    ScreenPoint point(int px,int py)const{
        // A wide steering pad must not amplify vertical motion. Both axes use
        // the same physical-pixel scale; strength uses its separate slider.
        const double scale=std::max({1,width-1,height-1});
        return {(double(px-x)-.5*(width-1))/scale,(double(py-y)-.5*(height-1))/scale};
    }
    double angle(int px)const{
        return std::clamp(double(px-x)/std::max(1,width-1),0.,1.)*(PI*.5);
    }
    void anchorStrength(double value,unsigned modifiers){
        strengthStartX=lastX;strengthAnchor=value;strengthGain=inputGain(modifiers);
    }
    void startStrength(double value,unsigned modifiers){
        anchorStrength((modifiers&KMOD_SHIFT)?value:angle(lastX),modifiers);
    }
    double strength(int px,unsigned modifiers,double current){
        if(inputGain(modifiers)!=strengthGain)anchorStrength(current,modifiers);
        return std::clamp(strengthAnchor+double(px-strengthStartX)/std::max(1,width-1)*(PI*.5)*strengthGain,0.,PI*.5);
    }
    void rebase(){const auto p=point(lastX,lastY);centerScrub=std::hypot(p.x,p.y)<rollCenterRadius;}
    bool begin(MenuControl kind,int pressed,int activePage,int left,int top,int w,int h,int px,int py){
        if(kind==MenuControl::Button||w<=0||h<=0||
           (pressed!=SDL_BUTTON_LEFT&&pressed!=SDL_BUTTON_RIGHT&&pressed!=SDL_BUTTON_MIDDLE)||
           (kind==MenuControl::TwistStrength&&pressed!=SDL_BUTTON_LEFT))return false;
        control=kind;button=pressed;page=activePage;x=left;y=top;width=w;height=h;lastX=px;lastY=py;rebase();
        return true;
    }
    void release(int released){if(button==released)cancel();}
};
struct SessionChange {
    bool view=false,dynamics=false,color=false,cancelDrag=false,cancelReverse=false;
    bool freeze=false,quit=false,bookmark=false,toggleReplayRecording=false,replayPause=false,replayTakeover=false,fullscreen=false,screenshot=false,reverse=false;
    double replayRateFactor=1.;
    bool hudPage=false,audioChanged=false,renderOrderChanged=false,twistDirectionInactive=false;
    int audioProfile=-1;
    double audioSlop=0;
};

struct FlightIntent {
    int forward=0,right=0,up=0;
    bool held=false;
    bool moving()const{return forward!=0||right!=0||up!=0;}
};
// Flight uses physical key positions for both event routing and held movement.
// A command chord owns its flight key until release, including after modifiers
// are released. Saving a bookmark must never turn into an accidental strafe.
#ifndef SEDONIBRUHT_NO_SDL
class FlightKeyboard {
    unsigned blocked=0;
    bool focused=true;
    inline static constexpr std::array<int,6> scans{{SDL_SCANCODE_W,SDL_SCANCODE_S,
        SDL_SCANCODE_A,SDL_SCANCODE_D,SDL_SCANCODE_Q,SDL_SCANCODE_E}};
    static unsigned bit(int scan){
        for(unsigned i=0;i<scans.size();++i)if(scans[i]==scan)return 1u<<i;
        return 0;
    }
public:
    static SDL_Keycode symbol(int scan){
        static constexpr SDL_Keycode symbols[]={SDLK_w,SDLK_s,SDLK_a,SDLK_d,SDLK_q,SDLK_e};
        for(unsigned i=0;i<scans.size();++i)if(scans[i]==scan)return symbols[i];
        return 0;
    }
    static bool movementKey(int scan,unsigned modifiers){
        return bit(scan)!=0&&!((scan==SDL_SCANCODE_D||scan==SDL_SCANCODE_S)&&(modifiers&KMOD_CTRL));
    }
    void key(int scan,bool down,unsigned modifiers,bool menuOpen){
        const auto mask=bit(scan);
        if(!down)blocked&=~mask;
        else if(menuOpen||!focused||!movementKey(scan,modifiers))blocked|=mask;
        else blocked&=~mask;
    }
    void blockHeld(const Uint8* keys){for(int scan:scans)if(keys[scan])blocked|=bit(scan);}
    void focus(bool active){focused=active;if(!active)blocked=(1u<<scans.size())-1;}
    bool canTakeOver(int scan,unsigned modifiers,bool menuOpen)const{
        return focused&&!menuOpen&&movementKey(scan,modifiers)&&!(blocked&bit(scan));
    }
    FlightIntent read(const Uint8* keys,unsigned modifiers,bool menuOpen)const{
        if(!focused||menuOpen)return {};
        auto down=[&](int scan){return keys[scan]&&movementKey(scan,modifiers)&&!(blocked&bit(scan));};
        FlightIntent out;
        out.forward=int(down(SDL_SCANCODE_W))-int(down(SDL_SCANCODE_S));
        out.right=int(down(SDL_SCANCODE_D))-int(down(SDL_SCANCODE_A));
        out.up=int(down(SDL_SCANCODE_E))-int(down(SDL_SCANCODE_Q));
        for(int scan:scans)out.held=out.held||down(scan);
        return out;
    }
};

#endif // SEDONIBRUHT_NO_SDL
class SessionController {
    ExplorerSession& state;
    ColorRandom colorRandom;
    const std::vector<UnitMap> unitMaps=algebraUnitMaps();
    void geometryChanged(bool dynamics) {
        auto& f=state.frame;auto& r=state.camera;auto& p=state.geometry;
        const auto position=cameraPosition(f,r);
        Frame next=makeFrame(p);next.u=f.u;next.dynamics=f.dynamics;
        if(state.ui.freeQ0)next.q0=f.q0;
        if(dynamics)next.axes=f.axes;
        focusCamera(next,r,position);f=next;r.thickness=p.thickness;
        if(!dynamics){state.ui.unitPermutation=0;rebuildNavigation(f,r,f.u);}
    }
    SessionChange finish(SessionChange change) {
        if(change.dynamics)prepareSessionDynamics(state.frame,state.options,state.ui.frozen);
        return change;
    }
public:
    explicit SessionController(ExplorerSession& session,uint64_t colorSeed=uint64_t(Clock::now().time_since_epoch().count()))
        :state(session),colorRandom(colorSeed){}
    SessionChange apply(const ExplorerCommand& command) {
        using A=ExplorerAction;
        auto& o=state.options;auto& p=state.geometry;auto& f=state.frame;
        auto& r=state.camera;auto& d=state.drawing;auto& ui=state.ui;
        SessionChange change;
        const double gain=inputGain(command.modifiers),amount=command.amount;
        const bool backwards=(command.modifiers&KMOD_SHIFT)!=0;
        const int index=command.argument;
        switch(command.action){
        case A::None:break;
        case A::Quit:change.quit=true;break;
        case A::Page:ui.page=std::clamp(index,0,2);change.cancelDrag=true;break;
        case A::NextPage:ui.page=(ui.page+1)%3;change.cancelDrag=true;break;
        case A::TwistMode:
            r.twistMode=index>0?true:index<0?false:!r.twistMode;change.cancelDrag=true;break;
        case A::TwistStrength:
            if(wheelTwist(f.u,r,command.modifiers,amount)){ui.animate=false;change.dynamics=true;}
            break;
        case A::TwistAngle:{
            if(!std::isfinite(amount))throw std::invalid_argument("Twist angle must be finite");
            const double angle=std::clamp(amount,0.,PI*.5);
            if(angle!=r.twistAngle){
                const auto before=f.u;r.twistAngle=angle;f.u=twistMultiplier(r);ui.animate=false;
                change.dynamics=!std::equal(before.v,before.v+dimension,f.u.v);
            }
            break;
        }
        case A::Bank:r.bank=std::clamp(index,0,3);break;
        case A::NextBank:r.bank=cycle(r.bank,4,backwards);break;
        case A::Freeze:ui.frozen=o.noGenerate||!ui.frozen;if(ui.frozen)ui.animate=false;change.freeze=true;break;
        case A::Bookmark:change.bookmark=true;break;
        case A::RecordReplay:change.toggleReplayRecording=true;break;
        case A::ReplayPause:change.replayPause=true;break;
        case A::ReplayRate:change.replayRateFactor=std::pow(2.,amount);break;
        case A::ReplayTakeover:change.replayTakeover=true;break;
        case A::ResetCamera:{
            const Frame previous=f;const bool twist=r.twistMode;
            const double twistAngle=r.twistAngle;
            const auto twistDirection=r.twistDirection;
            const auto twistTangents=r.twistTangents;
            homeCamera(o.preset,p,f,r);
            if(o.preset==5||o.preset==7)presetDynamics(f,r,o.preset);
            f.u=previous.u;f.q0=previous.q0;f.c0=previous.c0;f.e1=previous.e1;f.e2=previous.e2;f.dynamics=previous.dynamics;
            // O resets the camera only. At zero strength u cannot encode the
            // prepared direction; at any strength it cannot encode the tangent
            // frame that gives the next direction drag its meaning.
            r.twistMode=twist;r.twistAngle=twistAngle;
            r.twistDirection=twistDirection;r.twistTangents=twistTangents;
            rebuildNavigation(f,r,f.u);
            ui.unitPermutation=0;ui.animate=false;change.view=change.cancelDrag=change.cancelReverse=true;
        }break;
        case A::FocusQ0:focusCamera(f,r,f.q0);ui.animate=false;change.view=true;break;
        case A::CommitQ0:{
            const auto target=cameraPosition(f,r);
            if(dot(target-f.q0,target-f.q0)>1.e-22){f.q0=target;ui.freeQ0=true;ui.animate=false;change.dynamics=true;}
        }break;
        case A::Preset:
            if(index<1||index>8)break;
            o.preset=index;preset(p,index);f=makeFrame(p);homeCamera(index,p,f,r);presetDynamics(f,r,index);
            ui.freeQ0=index==5||index==7;ui.unitPermutation=0;ui.animate=false;
            o.domain=o.imageFields?SampleDomain::Image:defaultDomain;
            d=DrawParams{};if(index==1)ui.audioColor=false;
            change.dynamics=change.cancelDrag=change.cancelReverse=change.audioChanged=true;
            break;
        case A::UnitMap:case A::UnitSigns:{
            ui.frozen=true;ui.animate=false;change.freeze=true;
            const auto position=cameraPosition(f,r);const int step=backwards?-1:1;
            const int previous=ui.unitPermutation,groups=int(unitMaps.size())/16;
            const int next=command.action==A::UnitSigns?16*(previous/16)+(previous%16+16+step)%16:
                16*((previous/16+groups+step)%groups)+previous%16;
            for(auto& axis:f.axes)axis=unitMaps[next].apply(unitMaps[previous].apply(axis,true));
            ui.unitPermutation=next;focusCamera(f,r,position);rebuildNavigation(f,r,f.u);change.view=true;
        }break;
        case A::Knob:d.stepKnob(index<0?ui.colorKnob:index,int(amount)*(backwards?1:16));change.color=true;break;
        case A::NextKnob:ui.colorKnob=(ui.colorKnob+1)%3;break;
        case A::Measure:
            if(command.modifiers&KMOD_CTRL)colorRandom.measure(d);
            else{d.customMeasure=false;d.measure=cycle(d.measure,int(std::size(measureNames)),backwards);}
            change.color=true;break;
        case A::Palette:
            if(command.modifiers&KMOD_CTRL)colorRandom.palette(d);
            else{d.customPalette=false;d.palette=cycle(d.palette,int(std::size(palettes)),backwards);}
            change.color=true;break;
        case A::ColorAxis:
            if(command.modifiers&KMOD_CTRL)colorRandom.axis(d);
            else{d.customAxis=false;d.axis=cycle(d.axis,int(std::size(axisNames)),backwards);}
            change.color=true;break;
        case A::Exposure:d.exposure*=std::pow(1.2,amount*gain);change.color=true;break;
        case A::Potential:d.mode=(d.mode+1)%5;change.color=true;break;
        case A::OctaveGate:d.gate=!d.gate;change.color=true;break;
        case A::Responsiveness:o.responsiveness=std::clamp(o.responsiveness+.1*amount*gain,0.,1.);break;
        case A::NavigationHud:ui.navVisible=!ui.navVisible;break;
        case A::MemoryHud:ui.memVisible=!ui.memVisible;break;
        case A::HudPage:change.hudPage=true;break;
        case A::Animate:ui.animate=!ui.animate;change.view=true;break;
        case A::Depth:r.depth(std::clamp(index,0,13))+=.08*amount*gain;ui.animate=false;change.view=true;break;
        case A::Speed:ui.speed=std::clamp(ui.speed*std::pow(1.3,amount*gain),.02,5.);break;
        case A::DepthMode:r.depthMode=r.depthMode==index?1:index;change.view=true;break;
        case A::Sigma:r.sigma=std::clamp(r.sigma*std::pow(1.25,amount*gain),.004,2.);change.view=true;break;
        case A::Thickness:p.thickness=std::clamp(p.thickness*std::pow(1.25,amount*gain),.005,5.);r.thickness=p.thickness;change.view=true;break;
        case A::ParameterPlane:
            if(o.domain==defaultDomain||o.domain==SampleDomain::Image)o.domain=SampleDomain::Disk;
            p.parameterPlane=(p.parameterPlane+1)%std::size(planeNames);geometryChanged(true);change.dynamics=true;break;
        case A::OffsetDirection:p.offsetDirection=(p.offsetDirection+1)%std::size(directionNames);ui.freeQ0=false;geometryChanged(true);change.dynamics=true;break;
        case A::ViewPlane:p.viewPlane=(p.viewPlane+1)%std::size(screenNames);geometryChanged(false);change.view=true;break;
        case A::Slab:r.slabMode=(r.slabMode+1)%3;p.slabMode=r.slabMode;change.view=true;break;
        case A::Radius:p.radiusIndex=(p.radiusIndex+1)%3;geometryChanged(true);change.dynamics=true;break;
        case A::Q0Imaginary:{
            const double delta=.05*amount*gain;
            if(ui.freeQ0){
                const double length=std::sqrt(imaginaryNorm2(f.q0)),next=std::clamp(length+delta,0.,3.);
                if(next==length)break;
                if(length>1.e-12){const double scale=next/length;for(int i=1;i<dimension;++i)f.q0.v[i]*=scale;}
                else f.q0.v[2]=next;
            }else{
                const double next=std::clamp(p.offsetMagnitude+delta,0.,3.);
                if(next==p.offsetMagnitude)break;p.offsetMagnitude=next;
            }
            geometryChanged(true);change.dynamics=true;
        }break;
        case A::Q0Real:if(ui.freeQ0)f.q0.v[0]+=.05*amount*gain;else p.offsetReal+=.05*amount*gain;
            geometryChanged(true);change.dynamics=true;break;
        case A::Domain:
            if(o.imageFields)o.domain=o.domain==SampleDomain::Image?defaultDomain:SampleDomain::Image;
            else o.domain=o.domain==SampleDomain::Rectangle?defaultDomain:SampleDomain::Rectangle;
            change.dynamics=true;break;
        case A::ImageDepth:{
            if(o.domain!=SampleDomain::Image||!o.imageFields||!o.imageFields->hasDepth)break;
            ImageSettings next=o.image;
            if(backwards)next.depthMix=std::clamp(std::round((next.depthMix+amount*.1)*1000)/1000.,0.,1.);
            else next.level=std::clamp(next.level+int(amount),0,image_seed::maxLevel);
            if(next.level!=o.image.level||next.depthMix!=o.image.depthMix){o.image=next;change.dynamics=true;}
        }break;
        case A::AudioColor:ui.audioColor=!ui.audioColor;change.audioChanged=change.color=true;break;
        case A::AudioSpectrum:ui.audioSpectrum=!ui.audioSpectrum;change.audioChanged=change.color=true;break;
        case A::AudioNotes:ui.audioNotes=!ui.audioNotes;change.audioChanged=true;break;
        case A::AudioMode:ui.audioMode=(ui.audioMode+1)%AUDIO_MODES;change.audioChanged=change.color=true;break;
        case A::AudioSlop:change.audioSlop=.15*amount*gain;break;
        case A::AudioProfile:change.audioProfile=std::clamp(index,0,3);break;
        case A::Fullscreen:change.fullscreen=true;break;
        case A::Screenshot:change.screenshot=true;break;
        case A::RenderOrder:
            o.renderOrder=OrbitRenderOrder(cycle(int(o.renderOrder),4,backwards));
            change.renderOrderChanged=true;break;
        case A::Reverse:ui.page=0;change.cancelDrag=change.reverse=true;break;
        }
        return finish(change);
    }
    SessionChange twistDrag(int button,unsigned modifiers,ScreenPoint from,ScreenPoint to,bool centerScrub) {
        SessionChange change;auto& f=state.frame;const auto before=f.u;
        if(dragTwist(f.u,state.camera,button,modifiers,from,to,centerScrub)){
            state.ui.animate=false;change.dynamics=!std::equal(before.v,before.v+dimension,f.u.v);
            change.twistDirectionInactive=state.camera.twistAngle==0;
        }
        return finish(change);
    }
    SessionChange drag(int button,unsigned modifiers,ScreenPoint from,ScreenPoint to,bool centerScrub) {
        SessionChange change;auto& f=state.frame;auto& r=state.camera;
        if(r.twistMode&&button!=SDL_BUTTON_LEFT)return twistDrag(button,modifiers,from,to,centerScrub);
        if(dragCamera(f,r,button,modifiers,from,to,centerScrub)){
            state.ui.animate=false;change.view=true;
        }
        return finish(change);
    }
    SessionChange wheel(unsigned modifiers,ScreenPoint cursor,double ticks) {
        SessionChange change;auto& f=state.frame;auto& r=state.camera;
        if(r.twistMode)change.dynamics=wheelTwist(f.u,r,modifiers,ticks);
        else change.view=wheelCamera(f,r,modifiers,cursor,ticks);
        if(change.view||change.dynamics)state.ui.animate=false;
        return finish(change);
    }
    SessionChange fly(const FlightIntent& input,double dt,unsigned modifiers) {
        SessionChange change;
        if(!input.moving()||!(dt>0))return change;
        auto& f=state.frame;auto& r=state.camera;ensureNavigation(f,r);
        const double norm=std::sqrt(double(input.forward*input.forward+input.right*input.right+input.up*input.up));
        const double distance=std::min(.1,dt)*r.view.span*.7*inputGain(modifiers)/norm;
        const auto direction=navigationDirection(r,2*modifierSlot(modifiers))*input.forward+
            f.axes[0]*input.right-f.axes[1]*input.up;
        for(int i=0;i<dimension;++i)r.coordinate(i)+=distance*dot(direction,f.axes[i]);
        state.ui.animate=false;change.view=true;
        return change;
    }
    bool alignNavigation(double dt,bool gestureHeld) {
        return advanceNavigationAlignment(state.frame,state.camera,state.frame.u,dt,gestureHeld);
    }
    SessionChange animate(double dt,const DepthSpan& span) {
        SessionChange change;
        if(!state.ui.animate)return change;
        auto& depth=state.camera.depth(0);auto& forward=state.ui.movieForward;
        depth+=(forward?1:-1)*state.ui.speed*dt;
        if(depth>span.hi){depth=2*span.hi-depth;forward=false;}
        if(depth<span.lo){depth=2*span.lo-depth;forward=true;}
        depth=std::clamp(depth,span.lo,span.hi);change.view=true;
        return change;
    }
};

#ifndef SEDONIBRUHT_NO_SDL
// Input bindings translate intent only; they never touch state or GPU resources.
static ExplorerCommand keyboardCommand(SDL_Keycode key,unsigned modifiers,int page,bool replay=false) {
    using A=ExplorerAction;
    auto command=[&](A action,int argument=0,double amount=1.){return ExplorerCommand{action,argument,amount,modifiers};};
    if(key==SDLK_d&&(modifiers&KMOD_CTRL)&&(modifiers&KMOD_SHIFT))return command(A::RecordReplay);
    if(replay&&(modifiers&KMOD_CTRL)){
        if(key==SDLK_SPACE)return command(A::ReplayPause);
        if(key==SDLK_MINUS||key==SDLK_KP_MINUS)return command(A::ReplayRate,0,-1);
        if(key==SDLK_EQUALS||key==SDLK_KP_PLUS)return command(A::ReplayRate,0,1);
    }
    if(key==SDLK_TAB)return command(A::NextPage);
    // The menus are another view of these commands, not a separate key map.
    if(page&&key==SDLK_ESCAPE)return command(A::Page,0);
    if((modifiers&KMOD_CTRL)&&key>=SDLK_1&&key<=SDLK_4)
        return command(A::Bank,int(key-SDLK_1));
    switch(key){
    case SDLK_ESCAPE:return command(A::Quit);
    case SDLK_BACKQUOTE:return command(modifiers&KMOD_CTRL?
        (modifiers&KMOD_ALT?A::UnitSigns:A::UnitMap):A::NextBank);
    case SDLK_u:return command(A::ColorAxis);
    case SDLK_LEFTBRACKET:return modifiers&KMOD_ALT?command(A::TwistStrength,0,-1):command(A::Knob,-1,-1);
    case SDLK_RIGHTBRACKET:return modifiers&KMOD_ALT?command(A::TwistStrength,0,1):command(A::Knob,-1,1);
    case SDLK_PAGEUP:return command(A::Responsiveness,0,1);
    case SDLK_PAGEDOWN:return command(A::Responsiveness,0,-1);
    case SDLK_f:return command(A::NextKnob);
    case SDLK_h:return command(A::NavigationHud);
    case SDLK_m:return command(A::MemoryHud);
    case SDLK_i:return command(A::HudPage);
    case SDLK_1:return command(A::ImageDepth,0,-1);
    case SDLK_2:return command(A::ImageDepth,0,1);
    case SDLK_8:return command(A::Domain);
    case SDLK_SPACE:return command(A::Freeze);
    case SDLK_F9:return command(A::Animate);
    case SDLK_j:case SDLK_DOWN:return command(A::Depth,0,-1);
    case SDLK_l:case SDLK_UP:return command(A::Depth,0,1);
    case SDLK_LEFT:return command(A::Depth,1,-1);
    case SDLK_RIGHT:return command(A::Depth,1,1);
    case SDLK_SEMICOLON:return command(A::Speed,0,-1);
    case SDLK_QUOTE:return command(A::Speed,0,1);
    case SDLK_F10:return command(A::DepthMode,0);
    case SDLK_d:return modifiers&KMOD_CTRL?command(A::Bookmark):command(A::None);
    case SDLK_s:return command(modifiers&KMOD_CTRL?A::Screenshot:A::None);
    case SDLK_z:return command(A::Sigma,0,-1);
    case SDLK_x:return command(A::Sigma,0,1);
    case SDLK_k:return command(A::CommitQ0);
    case SDLK_F11:return command(A::Fullscreen);
    case SDLK_RETURN:return command(modifiers&KMOD_ALT?A::Fullscreen:A::CommitQ0);
    case SDLK_HOME:return command(A::ResetCamera);
    case SDLK_o:return command(modifiers&KMOD_SHIFT?A::OctaveGate:A::ResetCamera);
    case SDLK_END:return command(A::FocusQ0);
    case SDLK_r:return command(modifiers&KMOD_CTRL?A::Reverse:modifiers&KMOD_ALT?A::None:A::TwistMode);
    case SDLK_t:return command(A::Measure);
    case SDLK_y:return command(A::Palette);
    case SDLK_EQUALS:case SDLK_KP_PLUS:return command(A::Exposure,0,1);
    case SDLK_MINUS:case SDLK_KP_MINUS:return command(A::Exposure,0,-1);
    case SDLK_a:return command(A::None);
    case SDLK_p:return modifiers&KMOD_CTRL?command(A::DepthMode,2):command(A::Potential);
    case SDLK_g:return command(modifiers&KMOD_CTRL?A::AudioColor:A::AudioSpectrum);
    case SDLK_n:return command(A::AudioMode);
    case SDLK_b:return command(modifiers&KMOD_CTRL?A::RenderOrder:A::AudioNotes);
    case SDLK_COMMA:return command(A::AudioSlop,0,-1);
    case SDLK_PERIOD:return command(A::AudioSlop,0,1);
    case SDLK_3:return command(A::ParameterPlane);
    case SDLK_4:return command(A::OffsetDirection);
    case SDLK_5:return command(A::ViewPlane);
    case SDLK_6:return command(A::Slab);
    case SDLK_7:return command(A::Radius);
    case SDLK_q:case SDLK_e:return command(A::None);
    case SDLK_9:return command(modifiers&KMOD_ALT?A::Q0Imaginary:A::Q0Real,0,-1);
    case SDLK_0:return command(modifiers&KMOD_ALT?A::Q0Imaginary:A::Q0Real,0,1);
    case SDLK_c:return command(A::Thickness,0,-1);
    case SDLK_v:return command(A::Thickness,0,1);
    case SDLK_F12:return command(A::Screenshot);
    default:
        if(key>=SDLK_F1&&key<=SDLK_F8){
            const int preset=1+int(key-SDLK_F1);
            if(preset>=5&&(modifiers&KMOD_SHIFT))return command(A::AudioProfile,preset-5);
            return command(A::Preset,preset);
        }
        return {};
    }
}

#endif // SEDONIBRUHT_NO_SDL
// Owns the producer/backend/replay lifetimes and publishes one immutable
// numerical request per frame. Input only marks requested state changes.
class OrbitPipeline {
    static std::unique_ptr<OrbitBackend> initializedBackend(const ExplorerSession& state) {
        auto result=makeBackend(state.options);
        if(result->grid()!=state.camera.grid)result->resizeGrid(state.camera.grid);
        return result;
    }
    std::unique_ptr<OrbitBackend> compute;
    OrbitProducer generation;
    Projection projection;
    Frame orbitFrame;
    Reproject orbitCamera;
    CacheSnapshot retained;
    bool viewRequested=false,dynamicsRequested=false;
    unsigned replayBatch=8192;
    uint64_t renderedThisFrame=0;
public:
    struct Commit {bool changed=false,dynamics=false;};
    explicit OrbitPipeline(const ExplorerSession& state):
        compute(initializedBackend(state)),generation(*compute,state.options,state.frame,state.camera),
        orbitFrame(state.frame),orbitCamera(state.camera),retained(generation.snapshot()) {
        if(dynamic_cast<CpuBackend*>(compute.get()))replayBatch=512;
    }
    OrbitBackend& backend(){return *compute;}
    OrbitProducer& producer(){return generation;}
    Projection& replay(){return projection;}
    const Frame& frame()const{return orbitFrame;}
    const Reproject& camera()const{return orbitCamera;}
    const CacheSnapshot& snapshot()const{return retained;}
    void requestView(){viewRequested=true;}
    void requestDynamics(){dynamicsRequested=true;viewRequested=true;}
    bool pendingView()const{return viewRequested;}
    void refresh(){retained=generation.snapshot();}
    Commit commit(const ExplorerSession& state,bool allowView) {
        if(!dynamicsRequested&&!(viewRequested&&allowView))return {};
        const bool dynamics=dynamicsRequested;
        orbitFrame=state.frame;orbitCamera=state.camera;
        generation.aim(orbitFrame,orbitCamera,state.options.domain,state.options.image,dynamics,state.options.maxIter,int(state.options.adaptive));
        refresh();
        if(dynamics){compute->normalization={};projection.reset(*compute,retained.view);}
        dynamicsRequested=viewRequested=false;
        return {true,dynamics};
    }
    unsigned renderOrbits(ProjectionMode mode,OrbitRenderOrder order=OrbitRenderOrder::Relevant) {
        const auto start=Clock::now();unsigned total=0;
        const double budgetMs=mode==ProjectionMode::Preview?6.:10.;
        do{
            const auto slice=Clock::now();
            const unsigned used=projection.advance(*compute,retained,orbitFrame,orbitCamera,replayBatch,mode,order);
            if(!used)break;
            total+=used;
            replayBatch=unsigned(std::clamp(used*std::clamp(5./std::max(.1,milliseconds(slice)),.65,1.35),64.,65536.));
        }while(milliseconds(start)<budgetMs);
        renderedThisFrame+=total;
        return total;
    }
    void presented(){generation.presented(retained.view,renderedThisFrame);renderedThisFrame=0;}
};

static int runBenchmark(ExplorerSession& session,OrbitPipeline& pipeline,Clock::time_point started){
    auto& opt=session.options;auto& frame=session.frame;auto& rp=session.camera;
    auto& producer=pipeline.producer();auto* backend=&pipeline.backend();
    producer.waitBenchmark();
    const auto cache=producer.snapshot();
    double genTime=milliseconds(started)/1000.;
    std::cout<<"Generation with no display loop: "<<cache.trials<<" trials, "<<cache.accepted
             <<" candidates, "<<cache.size()<<" retained ("<<cache.hotBlocks<<" memory blocks, "<<cache.blocks.size()-cache.hotBlocks<<" disk blocks), "<<cache.evicted<<" blocks evicted, "
             <<uint64_t(cache.trials/std::max(.000001,genTime))<<" trials/s, "
             <<uint64_t(cache.accepted/std::max(.000001,genTime))<<" candidates/s\n";
    if(!opt.noGenerate && cache.accepted<opt.seeds){std::cerr<<"Sampling exhausted the empty-view trial budget\n";return 2;}
    std::vector<double> times;
    for(int j=0;j<opt.frames;++j){
        rp.depth(0)=DEPTH_MIN+(DEPTH_MAX-DEPTH_MIN)*(.5-.5*std::cos(2*PI*j/opt.frames));
        const auto begin=Clock::now();backend->clear();size_t left=opt.active;
        for(const auto& b:cache.blocks){
            unsigned n=unsigned(std::min<size_t>(left,b.count));if(!n)break;
            auto records=b.load(*backend);
            if(!records)throw std::runtime_error("Benchmark lost a retained disk block");
            backend->replay(*records,0,n,frame,rp);left-=n;
        }
        times.push_back(milliseconds(begin));
    }
    std::sort(times.begin(),times.end());
    std::cout<<std::fixed<<std::setprecision(2)<<"Replayed "<<std::min(cache.size(),opt.active)
             <<" seeds/frame over "<<times.size()<<" views; median "<<times[times.size()/2]
             <<" ms, p95 "<<times[std::min(times.size()-1,size_t(.95*times.size()))]<<" ms\n";
    return 0;
}

// On-demand CPU exploration uses the same native parameters and evaluator.
namespace cpu_scout {
// CPU scout geometry. Included inside namespace cpu_scout, after the native
// session/controller/pipeline types. These commands change native parameters;
// they do not replace the evaluator or the renderer.
static std::string geomLower(std::string text){
    for(char& c:text)if(c>='A'&&c<='Z')c=char(c-'A'+'a');
    return text;
}
static double geomNumber(const std::string& text,const char* name){
    size_t used=0;double value=0;
    try{value=std::stod(text,&used);}catch(const std::exception&){
        throw std::invalid_argument(std::string(name)+" requires a finite number");
    }
    if(used!=text.size()||!std::isfinite(value))
        throw std::invalid_argument(std::string(name)+" requires a finite number");
    return value;
}
static int geomInteger(const std::string& text,int low,int high,const char* name){
    if(text.empty())throw std::invalid_argument(std::string("Missing ")+name);
    unsigned value=0;
    for(char c:text){
        if(c<'0'||c>'9'||value>unsigned(high))
            throw std::invalid_argument(std::string(name)+" is out of range");
        value=value*10u+unsigned(c-'0');
    }
    if(value<unsigned(low)||value>unsigned(high))
        throw std::invalid_argument(std::string(name)+" is out of range");
    return int(value);
}
static void geomArity(const std::vector<std::string>& words,size_t size,const char* usage){
    if(words.size()!=size)throw std::invalid_argument(std::string("Use: ")+usage);
}
static double geomNorm(const Sedenion& v){
    double result=0;for(double x:v.v)result=std::hypot(result,x);return result;
}
static Sedenion geomUnit(const Sedenion& v,const char* name){
    double scale=0;for(double x:v.v){
        if(!std::isfinite(x))throw std::invalid_argument(std::string(name)+" must be finite");
        scale=std::max(scale,std::abs(x));
    }
    if(!(scale>0))throw std::invalid_argument(std::string(name)+" must be nonzero");
    Sedenion result{};
    for(int i=0;i<dimension;++i)result.v[i]=v.v[i]/scale;
    const double length=geomNorm(result);
    return result*(1./length);
}
static void geomCheckPosition(const Sedenion& point,const char* name){
    for(double x:point.v)if(!std::isfinite(x)||std::abs(x)>std::numeric_limits<float>::max())
        throw std::invalid_argument(std::string(name)+" coordinates must fit finite FP32 values");
}
static Sedenion geomImaginaryDirection(const ExplorerSession& state){
    Sedenion direction=state.frame.u;direction.v[0]=0;
    if(geomNorm(direction)>0)return geomUnit(direction,"Im(u)");
    static constexpr int support[]={1,8,9,10};
    for(int i=0;i<4;++i)direction.v[support[i]]=state.camera.twistDirection[i];
    return geomUnit(direction,"saved Twist direction");
}
static int geomAxisIndex(std::string token){
    token=geomLower(token);
    if(!token.empty()&&token[0]=='e')token.erase(0,1);
    return geomInteger(token,0,15,"basis axis (e0..e15)");
}
static int geomBankIndex(std::string token){
    token=geomLower(token);
    if(token.compare(0,4,"bank")==0)token.erase(0,4);
    return geomInteger(token,0,3,"bank (0..3)");
}
static Sedenion geomAxisVector(const ExplorerSession& state,std::string token){
    token=geomLower(token);
    if(token=="u")return geomImaginaryDirection(state);
    if(token=="null")return (basisUnit(4)-basisUnit(15))*std::sqrt(.5);
    if(token=="partner")return (basisUnit(4)+basisUnit(15))*std::sqrt(.5);
    Sedenion out{};size_t at=0;unsigned terms=0;
    while(at<token.size()){
        int sign=1;
        if(token[at]=='+'||token[at]=='-'){sign=token[at]=='-'?-1:1;++at;}
        else if(at!=0)throw std::invalid_argument("Axis expressions require + or - between eN terms");
        if(at>=token.size()||token[at]!='e'||++terms>32)
            throw std::invalid_argument("Use e0..e15, u, null, partner, or an expression such as e4-e15");
        const size_t begin=++at;
        while(at<token.size()&&token[at]>='0'&&token[at]<='9')++at;
        const int axis=geomInteger(token.substr(begin,at-begin),0,15,"basis axis (e0..e15)");
        out.v[axis]+=sign;
    }
    return geomUnit(out,"axis expression");
}
static Sedenion geomCoordinates(const std::vector<std::string>& words,size_t first,const char* name){
    if(words.size()!=first+dimension)
        throw std::invalid_argument(std::string(name)+" requires all 16 coordinates in e0..e15 order");
    Sedenion point{};
    for(int i=0;i<dimension;++i)point.v[i]=geomNumber(words[first+i],name);
    geomCheckPosition(point,name);return point;
}
static double geomRadians(const std::string& token){
    return std::remainder(geomNumber(token,"angle in degrees"),360.)*(PI/180.);
}
static std::array<Sedenion,dimension> geomCompletePlane(Sedenion x,Sedenion y){
    std::array<Sedenion,dimension> axes{};
    axes[0]=geomUnit(x,"first plane axis");y=geomUnit(y,"second plane axis");
    for(int pass=0;pass<2;++pass)y=y-axes[0]*dot(y,axes[0]);
    if(geomNorm(y)<1.e-10)throw std::invalid_argument("Plane axes are parallel or numerically indistinguishable");
    axes[1]=geomUnit(y,"second plane axis");
    int count=2;
    for(int k=0;k<dimension&&count<dimension;++k){
        auto next=basisUnit(k);
        for(int pass=0;pass<2;++pass)for(int j=0;j<count;++j)next=next-axes[j]*dot(next,axes[j]);
        if(geomNorm(next)>1.e-10)axes[count++]=geomUnit(next,"completed camera axis");
    }
    if(count!=dimension)throw std::invalid_argument("Could not complete camera plane");
    return axes;
}
static void geomOrthonormalize(Frame& frame){
    for(int i=0;i<dimension;++i){
        auto q=frame.axes[i];
        for(int pass=0;pass<2;++pass)for(int j=0;j<i;++j)q=q-frame.axes[j]*dot(q,frame.axes[j]);
        if(geomNorm(q)<1.e-10)throw std::invalid_argument("Degenerate camera frame");
        frame.axes[i]=geomUnit(q,"camera axis");
    }
}
static void geomRotate(ExplorerSession& state,const Sedenion& a,const Sedenion& b,double angle){
    const auto center=cameraPosition(state.frame,state.camera);
    rotateNavigationPlane(state.frame,state.camera,a,b,angle);
    geomOrthonormalize(state.frame);focusCamera(state.frame,state.camera,center);
}
static void geomFinish(ExplorerSession& state,SessionChange& change,bool dynamics,bool view){
    state.ui.animate=false;
    change.cancelDrag=change.cancelReverse=true;
    change.dynamics=change.dynamics||dynamics;change.view=change.view||view;
    if(dynamics)prepareSessionDynamics(state.frame,state.options,state.ui.frozen);
    rebuildNavigation(state.frame,state.camera,state.frame.u);
}

bool applyGeometry(ExplorerSession& state,const std::vector<std::string>& words,SessionChange& change){
    if(words.empty())return false;
    const auto verb=geomLower(words[0]);auto& f=state.frame;auto& r=state.camera;
    if(verb=="u"){
        geomArity(words,6,"u ANGLE_DEG E1 E8 E9 E10");
        const double degrees=geomNumber(words[1],"Twist strength");
        if(degrees<0||degrees>90)throw std::invalid_argument("Twist strength must be 0..90 degrees");
        Sedenion direction{};static constexpr int support[]={1,8,9,10};
        for(int i=0;i<4;++i)direction.v[support[i]]=geomNumber(words[i+2],"Twist direction");
        direction=geomUnit(direction,"Twist direction");
        for(int i=0;i<4;++i)r.twistDirection[i]=direction.v[support[i]];
        r.twistAngle=degrees==90?PI*.5:degrees*(PI/180.);
        f.u=twistMultiplier(r);syncTwistFromMultiplier(r,f.u);
        geomFinish(state,change,true,false);return true;
    }
    if(verb=="tilt"){
        geomArity(words,3,"tilt TANGENT_1_TO_3 DEGREES");
        const int tangent=geomInteger(words[1],1,3,"Twist tangent (1..3)")-1;
        const double angle=geomRadians(words[2]);
        rotateTwistDirection(r,tangent,angle);f.u=twistMultiplier(r);
        syncTwistFromMultiplier(r,f.u);geomFinish(state,change,true,false);return true;
    }
    if(verb=="q0"){
        if(words.size()==2&&geomLower(words[1])=="zero")f.q0={};
        else if(words.size()==2&&geomLower(words[1])=="camera")f.q0=cameraPosition(f,r);
        else if(words.size()==3&&!words[1].empty()&&geomLower(words[1])[0]=='e'){
            const int axis=geomAxisIndex(words[1]);const double value=geomNumber(words[2],"q0 coordinate");
            f.q0.v[axis]=value;
        }else f.q0=geomCoordinates(words,1,"q0");
        geomCheckPosition(f.q0,"q0");state.ui.freeQ0=true;
        geomFinish(state,change,true,false);return true;
    }
    if(verb=="center"){
        Sedenion center{};
        if(words.size()==2&&geomLower(words[1])=="zero"){}
        else if(words.size()==2&&geomLower(words[1])=="q0")center=f.q0;
        else if(words.size()==3&&!words[1].empty()&&geomLower(words[1])[0]=='e'){
            center=cameraPosition(f,r);const int axis=geomAxisIndex(words[1]);
            center.v[axis]=geomNumber(words[2],"center coordinate");
        }else center=geomCoordinates(words,1,"center");
        geomCheckPosition(center,"center");focusCamera(f,r,center);
        geomFinish(state,change,false,true);return true;
    }
    if(verb=="plane"){
        const auto center=cameraPosition(f,r);
        if(words.size()==2&&geomLower(words[1]).compare(0,6,"preset")==0){
            const int preset=geomInteger(words[1].substr(6),0,8,"plane preset (0..8)");
            auto parameters=state.geometry;parameters.viewPlane=preset;
            f.axes=makeFrame(parameters).axes;state.geometry.viewPlane=preset;
        }else{
            geomArity(words,3,"plane AXIS AXIS | plane preset0..preset8");
            f.axes=geomCompletePlane(geomAxisVector(state,words[1]),geomAxisVector(state,words[2]));
        }
        focusCamera(f,r,center);state.ui.unitPermutation=0;
        geomFinish(state,change,false,true);return true;
    }
    if(verb=="turn"){
        if(words.size()!=4&&words.size()!=5)
            throw std::invalid_argument("Use: turn x|y AXIS DEGREES | turn x|y BANK_0_TO_3 SLOT_1_TO_7 DEGREES");
        const auto screen=geomLower(words[1]);
        if(screen!="x"&&screen!="y")throw std::invalid_argument("Turn requires screen axis x or y");
        const int index=screen=="x"?0:1;
        Sedenion hidden{};
        if(words.size()==4)hidden=geomAxisVector(state,words[2]);
        else{
            const int bank=geomBankIndex(words[2]),slot=geomInteger(words[3],1,7,"navigation slot (1..7)")-1;
            rebuildNavigation(f,r,f.u);
            hidden=(bank<2?r.navigation:r.singularNavigation)[7*(bank%2)+slot];
        }
        for(int pass=0;pass<2;++pass)for(int j=0;j<2;++j)hidden=hidden-f.axes[j]*dot(hidden,f.axes[j]);
        if(geomNorm(hidden)<1.e-10)
            throw std::invalid_argument("Turn target has no component transverse to the screen; use roll for an in-plane rotation");
        hidden=geomUnit(hidden,"transverse turn target");const auto along=f.axes[index];
        geomRotate(state,along,hidden,geomRadians(words.back()));
        geomFinish(state,change,false,true);return true;
    }
    if(verb=="rotate"){
        geomArity(words,4,"rotate eI eJ DEGREES");
        const int a=geomAxisIndex(words[1]),b=geomAxisIndex(words[2]);
        if(a==b)throw std::invalid_argument("Ambient rotation requires two different basis axes");
        const auto x=basisUnit(a),y=basisUnit(b);
        geomRotate(state,x,y,geomRadians(words[3]));geomFinish(state,change,false,true);return true;
    }
    if(verb=="roll"){
        geomArity(words,2,"roll DEGREES");const auto x=f.axes[0],y=f.axes[1];
        geomRotate(state,x,y,geomRadians(words[1]));geomFinish(state,change,false,true);return true;
    }
    if(verb=="pan"){
        geomArity(words,3,"pan X_WORLD_DISTANCE Y_WORLD_DISTANCE");
        const double x=geomNumber(words[1],"pan x"),y=geomNumber(words[2],"pan y");
        const auto center=cameraPosition(f,r)+f.axes[0]*x+f.axes[1]*y;
        geomCheckPosition(center,"center");focusCamera(f,r,center);geomFinish(state,change,false,true);return true;
    }
    if(verb=="move"){
        geomArity(words,3,"move AXIS WORLD_DISTANCE");
        const auto direction=geomAxisVector(state,words[1]);const double distance=geomNumber(words[2],"distance");
        const auto center=cameraPosition(f,r)+direction*distance;
        geomCheckPosition(center,"center");focusCamera(f,r,center);geomFinish(state,change,false,true);return true;
    }
    if(verb=="zoom"){
        geomArity(words,2,"zoom ABSOLUTE_SPAN");const double span=geomNumber(words[1],"span");
        if(span<1.e-7||span>48)throw std::invalid_argument("Span must be 1e-7..48");
        r.view.span=span;geomFinish(state,change,false,true);return true;
    }
    if(verb=="projection"){
        geomArity(words,2,"projection full|slice");const auto mode=geomLower(words[1]);
        if(mode!="full"&&mode!="slice")throw std::invalid_argument("Projection must be full or slice");
        r.depthMode=mode=="full"?2:1;r.slabMode=mode=="full"?0:2;state.geometry.slabMode=r.slabMode;
        geomFinish(state,change,false,true);return true;
    }
    if(verb=="bank"||(verb.size()==5&&verb.compare(0,4,"bank")==0)){
        if(verb=="bank"){geomArity(words,2,"bank 0..3");r.bank=geomBankIndex(words[1]);}
        else{geomArity(words,1,"bank0 | bank1 | bank2 | bank3");r.bank=geomBankIndex(verb);}
        rebuildNavigation(f,r,f.u);return true;
    }
    return false;
}

void geometryHelp(std::ostream& out){
    out<<"GEOMETRY (angles in degrees; distances in world units):\n"
       <<"  u ANGLE E1 E8 E9 E10       canonical unit u, angle 0..90, normalized direction\n"
       <<"  tilt 1|2|3 DEGREES         rotate the stored Twist direction on S3\n"
       <<"  q0 zero|camera             set the orbit start, or q0 eN VALUE / 16 values\n"
       <<"  center zero|q0             set camera center, or center eN VALUE / 16 values\n"
       <<"  plane AXIS AXIS            set screen x/y and complete an orthonormal frame\n"
       <<"  plane preset0..preset8     select an existing screen plane directly\n"
       <<"  turn x|y AXIS DEGREES      turn toward the target's screen-transverse part\n"
       <<"  turn x|y BANK SLOT DEG     bank 0..3 (or bank0..bank3), slot 1..7\n"
       <<"  rotate eI eJ DEGREES       rotate camera in a fixed ambient basis plane\n"
       <<"  roll DEGREES | pan X Y | move AXIS DISTANCE | zoom ABSOLUTE_SPAN\n"
       <<"  projection full|slice | bank 0..3\n"
       <<"  AXIS: e0..e15, u (Imu direction), null=(e4-e15)/sqrt(2),\n"
       <<"        partner=(e4+e15)/sqrt(2), or signed sums such as e4-e15.\n"
       <<"  At scalar u, axis 'u' uses the saved Twist direction.\n"
       <<"  Rotations preserve the world center. Camera edits retain the source until fresh.\n"
       <<"  'null' is a fixed right-annihilator direction only for u=(e1+e10)/sqrt(2);\n"
       <<"  small sigmaMin alone does not imply an interesting orbit or a novel image.\n";
}

static double geomOffComplex2(const Sedenion& v,const Sedenion& imaginary){
    auto residual=v;residual.v[0]=0;
    for(int pass=0;pass<2;++pass)residual=residual-imaginary*dot(residual,imaginary);
    return std::max(0.,dot(residual,residual));
}
static double geomOutsideCore2(const Sedenion& v){
    double sum=0;for(int i:{4,5,6,7,12,13,14,15})sum+=v.v[i]*v.v[i];return sum;
}
static double geomDeparture(const Sedenion& v,const Sedenion& imaginary,bool core){
    double scale=0;for(double x:v.v)scale=std::max(scale,std::abs(x));
    if(scale==0)return 0;
    Sedenion normalized{};for(int i=0;i<dimension;++i)normalized.v[i]=v.v[i]/scale;
    const double total=dot(normalized,normalized);
    const double residual=core?geomOutsideCore2(normalized):geomOffComplex2(normalized,imaginary);
    return std::sqrt(std::clamp(residual/total,0.,1.));
}
static double geomSigmaMin(const Sedenion& u){
    return std::hypot(std::hypot(u.v[0],u.v[8]),
                      std::hypot(u.v[9],std::abs(u.v[1])-std::abs(u.v[10])));
}
void reportGeometry(std::ostream& out,const ExplorerSession& state){
    const auto& f=state.frame;const auto& r=state.camera;
    const auto imaginary=geomImaginaryDirection(state),center=cameraPosition(f,r);
    const auto fresh=samplingFrame(f,r,int(state.options.domain));
    std::ostringstream text;text<<std::setprecision(8)
        <<"GEOMETRY theta_deg="<<r.twistAngle*180/PI<<" sigma_min="<<geomSigmaMin(f.u)
        <<" bank="<<r.bank<<'('<<navigationBankName(r.bank)<<") span="<<r.view.span<<'\n'
        <<"  u[e0,e1,e8,e9,e10]="<<f.u.v[0]<<','<<f.u.v[1]<<','<<f.u.v[8]<<','<<f.u.v[9]<<','<<f.u.v[10]<<'\n'
        <<"  departure = norm outside subspace / vector norm (zero vector -> 0)\n"
        <<"  vector              off_Cu   outside_core\n";
    auto row=[&](const char* name,const Sedenion& v){
        text<<"  "<<std::left<<std::setw(19)<<name<<std::right<<std::fixed<<std::setprecision(5)
            <<geomDeparture(v,imaginary,false)<<"  "<<geomDeparture(v,imaginary,true)<<'\n';
    };
    row("q0",f.q0);row("camera_center",center);row("screen_x",f.axes[0]);row("screen_y",f.axes[1]);
    row("stored_origin",f.c0);row("stored_source_x",f.e1);row("stored_source_y",f.e2);
    row("next_fresh_origin",fresh.c0);row("next_fresh_x",fresh.e1);row("next_fresh_y",fresh.e2);
    const bool scalar=imaginaryNorm2(f.u)==0;
    if(scalar)text<<"  Scalar u: Cu uses the saved Twist direction as a reference; Im(u) has no unique direction.\n";
    else text<<"  Cu = span{e0, normalized Im(u)}; core = span{e0,e1,e2,e3,e8,e9,e10,e11}.\n";
    bool inComplex=true;
    for(const auto* v:{&f.q0,&fresh.c0,&fresh.e1,&fresh.e2})
        inComplex=inComplex&&geomDeparture(*v,imaginary,false)<1.e-6;
    if(inComplex)text<<"  Familiar complex slice: q0 and the next fresh source lie in Cu; even small sigma_min does not leave that slice.\n";
    text<<"  These are geometric diagnostics, not a novelty score. Inspect actual orbit motion as well.\n";
    out<<text.str();
}

struct GeomMotionStats {
    unsigned sampled=0,observed=0,shortOrbits=0,numericalStops=0,boundStops=0,diagnosticOnly=0,moving=0;
    uint64_t updates=0;
    std::vector<double> offComplex,outsideCore,rmsStep;
};
static GeomMotionStats geomMotion(const ExplorerSession& state,const Seed* seeds,unsigned count){
    GeomMotionStats stats;if(!seeds||count==0)return stats;
    const auto imaginary=geomImaginaryDirection(state);
    stats.sampled=std::min(64u,count);
    for(unsigned k=0;k<stats.sampled;++k){
        const unsigned index=unsigned((uint64_t(2*k+1)*count)/(2*stats.sampled));
        const Seed& seed=seeds[std::min(index,count-1)];
        // escape==0 also describes bounded square-map candidates (including
        // analytic interior shortcuts), not just rejected short trajectories.
        // Probe those candidates without changing their classification. Native
        // certified-radius and numerical stops still exclude unsafe endpoints.
        const unsigned budget=unsigned(std::max(0,state.options.maxIter));
        const unsigned limit=std::min({68u,seed.escape?seed.escape:budget,budget});
        if(!seed.escape)++stats.diagnosticOnly;
        if(limit<=4){++stats.shortOrbits;continue;}
        const auto plan=pointDynamics(state.frame.dynamics,seed.point,packPoint(state.frame.q0));
        const float radius2=dynRadius2(seed.point,float(state.frame.bailout2),plan);
        HostOrbitCursor orbit(seed.point,state.frame);auto previous=unpackPoint(packPoint(state.frame.q0));
        double energy=0,off=0,outside=0;unsigned observed=0;
        for(unsigned step=1;step<=limit;++step){
            const float before=dynNorm2(packPoint(previous));
            if(!dynFinite(before)||before>1.e30f){++stats.numericalStops;break;}
            const auto q=orbit.advance();const float norm=dynNorm2(packPoint(q));
            if(!dynFinite(norm)){++stats.numericalStops;break;}
            if(plan.lowerGrowth>0.f&&norm>radius2){++stats.boundStops;break;}
            const auto delta=q-previous;previous=q;
            if(step<=4)continue;
            ++observed;++stats.updates;
            energy+=dot(delta,delta);off+=geomOffComplex2(delta,imaginary);outside+=geomOutsideCore2(delta);
        }
        if(!observed){++stats.shortOrbits;continue;}
        ++stats.observed;
        if(energy>0){
            ++stats.moving;
            stats.offComplex.push_back(std::sqrt(std::clamp(off/energy,0.,1.)));
            stats.outsideCore.push_back(std::sqrt(std::clamp(outside/energy,0.,1.)));
            stats.rmsStep.push_back(std::sqrt(energy/observed));
        }
    }
    return stats;
}
static double geomMedian(std::vector<double> values){
    if(values.empty())return 0;
    std::sort(values.begin(),values.end());const size_t mid=values.size()/2;
    return values.size()%2?values[mid]:(values[mid-1]+values[mid])*.5;
}
void reportMotion(std::ostream& out,const ExplorerSession& state,const Seed* seeds,unsigned count){
    const auto stats=geomMotion(state,seeds,count);
    out<<"MOTION sampled="<<stats.sampled<<" observed="<<stats.observed<<" moving="<<stats.moving
       <<" short="<<stats.shortOrbits<<" numerical_stops="<<stats.numericalStops
       <<" bound_stops="<<stats.boundStops<<" zero_length_probes="<<stats.diagnosticOnly<<" increments="<<stats.updates<<'\n';
    if(stats.moving){
        std::ostringstream text;text<<std::setprecision(7)
            <<"  median off_Cu_increment="<<geomMedian(stats.offComplex)
            <<" outside_core_increment="<<geomMedian(stats.outsideCore)
            <<" rms_step="<<geomMedian(stats.rmsStep)<<'\n';out<<text.str();
    }else out<<"  No measurable post-burn-in motion in this sample; this is not a zero novelty score.\n";
    out<<"  Native FP32 candidate motion, first 4 updates skipped, at most 64 further updates each.\n"
       <<"  Zero-length candidates are probed diagnostically with native bound/numerical stops; classification is unchanged.\n"
       <<"  Fractions measure motion, so a constant transverse offset cannot inflate them.\n"
       <<"  Short sampling cannot establish global novelty or orbit boundedness.\n";
}

void geometrySelfTest(){
    auto require=[](bool ok,const char* what){if(!ok)throw std::runtime_error(std::string("CPU scout geometry self-test: ")+what);};
    Options options;options.cpu=true;options.preset=1;options.maxIter=96;options.domain=SampleDomain::CameraPotential;
    ExplorerSession session(options,std::nullopt);
    auto run=[&](std::initializer_list<const char*> tokens){
        std::vector<std::string> words;for(const char* token:tokens)words.emplace_back(token);
        ExplorerSession staged=session;SessionChange change;
        require(applyGeometry(staged,words,change),"recognized command");session=std::move(staged);return change;
    };
    auto reject=[&](std::initializer_list<const char*> tokens){
        std::vector<std::string> words;for(const char* token:tokens)words.emplace_back(token);
        bool thrown=false;try{ExplorerSession staged=session;SessionChange change;applyGeometry(staged,words,change);}
        catch(const std::invalid_argument&){thrown=true;}require(thrown,"invalid command rejection");
    };
    run({"u","0","1","0","0","-1"});
    require(session.frame.u.v[0]==1&&session.frame.u.v[1]==0&&session.camera.twistDirection[3]<-.7,"identity retains direction");
    run({"u","90","1","0","0","1"});
    require(session.frame.u.v[0]==0&&geomSigmaMin(session.frame.u)<1.e-14,"exact zero-divisor angle");
    require(geomNorm(navigationRightProduct(geomAxisVector(session,"null"),session.frame.u))<1.e-14,"canonical right annihilator");
    run({"tilt","2","17"});
    require(std::abs(dot(session.frame.u,session.frame.u)-1)<1.e-12,"tilt unit multiplier");
    run({"q0","zero"});run({"q0","e12","0.125"});
    require(session.frame.q0.v[12]==.125&&session.frame.q0.v[0]==0&&session.ui.freeQ0,"exact sparse q0");
    run({"center","q0"});run({"move","partner","0.27"});
    const auto center=cameraPosition(session.frame,session.camera),origin=session.frame.c0,sourceX=session.frame.e1,sourceY=session.frame.e2;
    require(!run({"plane","u","null"}).dynamics,"plane is geometric only");
    run({"turn","x","partner","32"});run({"turn","y","bank1","7","-19"});
    run({"rotate","e2","e14","47"});run({"roll","-26"});run({"projection","slice"});run({"bank","3"});
    require(geomNorm(cameraPosition(session.frame,session.camera)-center)<1.e-12,"rotations preserve world center");
    require(geomNorm(session.frame.c0-origin)==0&&geomNorm(session.frame.e1-sourceX)==0&&geomNorm(session.frame.e2-sourceY)==0,"camera controls preserve stored source");
    for(int i=0;i<16;++i)for(int j=0;j<16;++j)
        require(std::abs(dot(session.frame.axes[i],session.frame.axes[j])-(i==j?1.:0.))<1.e-12,"orthonormal complete frame");
    const auto snapshot=session.parameters();Frame restored{};Reproject camera;SedenionParams geometry;DrawParams drawing;SessionState ui;
    restoreParameters(snapshot,restored,camera,geometry,drawing,ui);
    require(geomNorm(cameraPosition(restored,camera)-center)<1.e-12,"native snapshot restoration");
    require(restored.q0.v[12]==.125&&geomNorm(restored.u-session.frame.u)<1.e-15,"snapshot preserves q0 and u");
    reject({"u","45","0","0","0","0"});reject({"u","91","1","0","0","0"});
    reject({"u","nan","1","0","0","0"});reject({"q0","e16",".2"});reject({"q0","e2","1oops"});
    reject({"center","1","2"});reject({"zoom","0"});reject({"zoom","49"});reject({"tilt","0","20"});
    reject({"plane","e4-e15","e15-e4"});reject({"plane","e1+","e2"});reject({"rotate","e1","e1","20"});
    run({"plane","e0","e1"});reject({"turn","x","e1","20"});
    run({"u","45","1","0","0","0"});run({"q0","zero"});
    auto makeSeed=[&](Sedenion c){return classifySeed(packPoint(c),1.f,packPoint(session.frame.q0),session.frame.dynamics,
        float(session.frame.bailout2),session.options.maxIter,MIN_ESCAPE_STEPS);};
    const auto complexSeed=makeSeed(basisUnit(0)*-.4+basisUnit(1)*.3);
    const auto transverseSeed=makeSeed(basisUnit(0)*-.4+basisUnit(1)*.3+basisUnit(4)*.12+basisUnit(12)*.05);
    const auto complex=geomMotion(session,&complexSeed,1),transverse=geomMotion(session,&transverseSeed,1);
    require(complex.moving==1&&geomMedian(complex.offComplex)<1.e-12,"complex motion stays in Cu");
    require(transverse.moving==1&&geomMedian(transverse.offComplex)>.001&&geomMedian(transverse.outsideCore)>.001,"transverse motion is detected");
    require(complex.updates<=64&&transverse.updates<=64,"diagnostic work cap");
    run({"u","0","1","0","0","0"});
    const auto boundedSquare=makeSeed(basisUnit(0)*-.4+basisUnit(4)*.3+basisUnit(12)*.05);
    const auto bounded=geomMotion(session,&boundedSquare,1);
    require(boundedSquare.escape==0&&bounded.moving==1&&bounded.diagnosticOnly==1&&geomMedian(bounded.outsideCore)>.001,
        "bounded square candidate is probed despite zero rendered length");
    const auto shortCrossing=makeSeed(basisUnit(0)*10.+basisUnit(1)*.1);
    const auto shortProbe=geomMotion(session,&shortCrossing,1);
    require(shortCrossing.escape==0&&shortProbe.updates==0&&shortProbe.boundStops==1&&shortProbe.shortOrbits==1,
        "rejected early crossing stops before diagnostic burn-in");
}

// Bounded CPU scouting. Numerical kernels, five histogram channels and native
// replay snapshots are shared with the interactive application. Only work
// scheduling, candidate count and image resolution differ.
static constexpr unsigned maximumCandidates=262144;
static constexpr size_t retainedPoolBudget=256ull*1024*1024;
static constexpr size_t maximumUndo=16,maximumMarks=8;

static bool sameScoutPoint(const Sedenion& a,const Sedenion& b){
    return std::equal(a.v,a.v+dimension,b.v);
}
static bool sameClassification(const Frame& a,int limitA,const Frame& b,int limitB){
    const auto& x=a.dynamics;const auto& y=b.dynamics;
    return limitA==limitB&&sameScoutPoint(a.q0,b.q0)&&a.bailout2==b.bailout2&&minEscape(a)==minEscape(b)&&
        x.kernel==y.kernel&&x.precision==y.precision&&x.dimension==y.dimension&&x.family==y.family&&
        x.supportMask==y.supportMask&&x.lowerGrowth==y.lowerGrowth&&x.fullLowerGrowth==y.fullLowerGrowth&&
        x.tensorScale==y.tensorScale&&std::equal(x.u.v,x.u.v+dimension,y.u.v);
}

// A published pool is immutable. Every attempted parameter point is retained,
// including unrendered points. Undo/marks share ownership without copying it.
struct Pool {
    Storage storage;
    unsigned count=0;
    uint64_t id=0,first=0;
    Frame sourceFrame,classifiedFrame;
    Reproject sourceCamera;
    Options sourceOptions;
    PotentialProposal proposal;
    int classifiedLimit=0;
};
using PoolRef=std::shared_ptr<const Pool>;

class ScoutSampler {
public:
    CpuBackend backend{false};
    PoolRef prepare(const ExplorerSession& state,const PoolRef& prior,unsigned total,uint64_t first=0,uint64_t id=1){
        if(!total||total>maximumCandidates)throw std::invalid_argument("Candidate count must be 1..262144");
        if(prior&&total<prior->count)throw std::invalid_argument("A held pool cannot shrink; use fresh, then preview N");
        if(prior&&total==prior->count&&sameClassification(prior->classifiedFrame,prior->classifiedLimit,state.frame,state.options.maxIter))return prior;
        if(first>UINT64_MAX-total)throw std::runtime_error("Scout sampling sequence exhausted");
        auto next=std::make_shared<Pool>();
        if(prior)*next=*prior;
        else{
            next->id=id;next->first=first;next->sourceFrame=state.frame;next->sourceCamera=state.camera;
            next->sourceOptions=state.options;
            if(state.options.domain==SampleDomain::Image){
                if(!state.options.imageFields)throw std::runtime_error("Image sampling has no loaded source image");
                next->proposal.imageAtlas=state.options.imageFields->atlas(state.options.image.level,state.options.image.depthMix);
            }
            next->proposal.build(state.frame,state.options.maxIter,state.options.adaptive&&!classicDynamics(state.frame),state.options.domain);
        }
        if(next->first>UINT64_MAX-total)throw std::runtime_error("Scout sampling sequence exhausted");
        next->storage=backend.allocate(total);
        const unsigned oldCount=prior?prior->count:0;
        if(oldCount){
            if(sameClassification(prior->classifiedFrame,prior->classifiedLimit,state.frame,state.options.maxIter))
                backend.append(*next->storage,0,*prior->storage,0,oldCount);
            else backend.reclassify(*next->storage,*prior->storage,oldCount,state.frame,state.camera,state.options.maxIter);
        }
        if(total>oldCount){
            const unsigned capacity=std::min(backend.batchSize(),total-oldCount);
            auto generated=backend.allocate(capacity);
            const bool reclassify=!sameClassification(next->sourceFrame,next->sourceOptions.maxIter,state.frame,state.options.maxIter);
            Storage current=reclassify?backend.allocate(capacity):generated;
            for(unsigned at=oldCount;at<total;){
                const unsigned count=std::min(capacity,total-at);
                const auto produced=backend.generate(*generated,next->first+at,count,next->sourceFrame,next->sourceCamera,
                    next->sourceOptions.maxIter,next->proposal);
                if(produced!=count)throw std::runtime_error("CPU sampler did not retain every attempted candidate");
                if(reclassify)backend.reclassify(*current,*generated,count,state.frame,state.camera,state.options.maxIter);
                backend.append(*next->storage,at,*current,0,count);at+=count;
            }
        }
        next->count=total;next->classifiedFrame=state.frame;next->classifiedLimit=state.options.maxIter;
        return next;
    }
    void render(const ExplorerSession& state,const PoolRef& pool,std::vector<uint32_t>& pixels){
        if(!pool||!sameClassification(pool->classifiedFrame,pool->classifiedLimit,state.frame,state.options.maxIter))
            throw std::runtime_error("Scout render requires a fully classified immutable pool");
        if(backend.grid()!=state.camera.grid)backend.resizeGrid(state.camera.grid);
        backend.clear();
        for(unsigned at=0;at<pool->count;){
            const unsigned count=std::min(8192u,pool->count-at);
            backend.replay(*pool->storage,at,count,state.frame,state.camera);at+=count;
        }
        // Independent inspections use current-bin normalization, without a
        // wall-clock fade from a previous camera or color choice.
        backend.normalization={};AudioVisual audio;
        if(!backend.color(pixels,state.drawing,audio,true,true))
            throw std::runtime_error("CPU scout color pass did not complete");
    }
};

static uint64_t scoutInteger(const std::string& text,uint64_t low,uint64_t high,const char* label){
    if(text.empty()||text.front()=='-')throw std::invalid_argument(std::string(label)+" is out of range");
    size_t end=0;uint64_t value=0;
    try{value=std::stoull(text,&end);}catch(const std::exception&){throw std::invalid_argument(std::string("Invalid ")+label);}
    if(end!=text.size()||value<low||value>high)throw std::invalid_argument(std::string(label)+" is out of range");
    return value;
}
static double scoutReal(const std::string& text,double low,double high,const char* label){
    size_t end=0;double value=0;
    try{value=std::stod(text,&end);}catch(const std::exception&){throw std::invalid_argument(std::string("Invalid ")+label);}
    if(end!=text.size()||!std::isfinite(value)||value<low||value>high)
        throw std::invalid_argument(std::string(label)+" is out of range");
    return value;
}
static void scoutArity(const std::vector<std::string>& words,size_t count,const char* syntax){
    if(words.size()!=count)throw std::invalid_argument(std::string("Usage: ")+syntax);
}
static std::string scoutName(const std::string& value){
    if(value.empty()||value.size()>64)throw std::invalid_argument("Names must contain 1..64 letters, digits, underscores or hyphens");
    for(char c:value)if(!((c>='a'&&c<='z')||(c>='A'&&c<='Z')||(c>='0'&&c<='9')||c=='_'||c=='-'))
        throw std::invalid_argument("Names may contain only letters, digits, underscores or hyphens");
    return value;
}
static std::vector<std::string> scoutWords(const std::string& line){
    if(line.size()>2048)throw std::invalid_argument("A scout command may contain at most 2048 bytes");
    std::istringstream input(line.substr(0,line.find('#')));std::vector<std::string> words;std::string word;
    while(input>>word)words.push_back(word);
    return words;
}
static std::string scoutLabel(const std::vector<std::string>& words){
    std::string result;
    for(const auto& word:words){if(!result.empty())result+=' ';result+=word;}
    return result;
}

static std::string scoutBitmap(const GridSize& grid,const std::vector<uint32_t>& pixels){
    if(pixels.size()!=size_t(grid.count))throw std::runtime_error("Scout image size mismatch");
    const size_t stride=(size_t(grid.width)*3+3)&~size_t(3),length=54+stride*size_t(grid.height);
    if(length>UINT32_MAX)throw std::runtime_error("Scout bitmap exceeds BMP size limit");
    std::string bytes(length,'\0');bytes[0]='B';bytes[1]='M';
    auto u16=[&](size_t at,uint16_t x){for(unsigned k=0;k<2;++k)bytes[at+k]=char((x>>(8*k))&255);};
    auto u32=[&](size_t at,uint32_t x){for(unsigned k=0;k<4;++k)bytes[at+k]=char((x>>(8*k))&255);};
    u32(2,uint32_t(length));u32(10,54);u32(14,40);u32(18,uint32_t(grid.width));u32(22,uint32_t(grid.height));
    u16(26,1);u16(28,24);u32(34,uint32_t(length-54));
    for(int y=0;y<grid.height;++y)for(int x=0;x<grid.width;++x){
        const uint32_t p=pixels[size_t(y)*grid.width+x];const size_t at=54+size_t(grid.height-1-y)*stride+size_t(x)*3;
        bytes[at]=char(p&255);bytes[at+1]=char((p>>8)&255);bytes[at+2]=char((p>>16)&255);
    }
    return bytes;
}

struct ScoutVersion {
    ExplorerSession state;
    PoolRef pool;
};

class Runtime {
    ExplorerSession& state;
    ScoutSampler sampler;
    PoolRef pool;
    std::deque<ScoutVersion> undoStates,redoStates;
    std::map<std::string,ScoutVersion> marks;
    ColorRandom random{uint64_t(Clock::now().time_since_epoch().count())};
    std::unique_ptr<navigation_stream::Recorder> recorder;
    const Clock::time_point started=Clock::now();
    std::filesystem::path directory,manifestPath,latestPath;
    std::string runStem,manifest;
    uint64_t sequence=1,nextFirst=0,nextPoolId=1;
    unsigned imageNumber=0;
    bool ready=false;
    double elapsed()const{return std::chrono::duration<double>(Clock::now()-started).count();}
    static unsigned renderableCount(const PoolRef& p){
        unsigned count=0;if(p)for(unsigned k=0;k<p->count;++k)count+=p->storage->host[k].escape!=0;return count;
    }
    static size_t retainedBytes(const PoolRef& current,const std::deque<ScoutVersion>& undo,const std::deque<ScoutVersion>& redo,
                                const std::map<std::string,ScoutVersion>& saved){
        std::vector<const Pool*> unique;size_t bytes=0;
        auto add=[&](const PoolRef& p){
            if(!p||std::find(unique.begin(),unique.end(),p.get())!=unique.end())return;
            unique.push_back(p.get());
            // Includes an allowance for the bounded adaptive proposal arrays.
            bytes+=size_t(p->count)*sizeof(Seed)+2ull*1024*1024;
        };
        add(current);for(const auto& s:undo)add(s.pool);for(const auto& s:redo)add(s.pool);for(const auto& s:saved)add(s.second.pool);
        return bytes;
    }
    static void trimMemory(const PoolRef& current,std::deque<ScoutVersion>& undo,std::deque<ScoutVersion>& redo,
                           const std::map<std::string,ScoutVersion>& saved){
        while(undo.size()>maximumUndo)undo.pop_front();while(redo.size()>maximumUndo)redo.pop_front();
        while(retainedBytes(current,undo,redo,saved)>retainedPoolBudget){
            if(!undo.empty())undo.pop_front();else if(!redo.empty())redo.pop_front();
            else throw std::invalid_argument("Pinned marks exceed the scout memory budget; unmark a saved population first");
        }
    }
    navigation_io::Snapshot snapshot(const ExplorerSession& s,const PoolRef& p,bool complete)const{
        auto result=s.parameters();
        // Match Recorder::payload exactly, including its portable local paths.
        for(const char* key:{"options.cacheDir","options.recordDir","options.historyPath","options.bookmarkPath"})result.set(key,"");
        result.set("numerical.backend",sampler.backend.name()).set("scout.ready",complete)
            .set("scout.candidates",p?p->count:0u).set("scout.source_id",p?p->id:0ull)
            .set("scout.pending",complete?0u:(p?p->count:0u)).set("scout.rebuilding",false);
        if(p){
            const Frame actual=samplingFrame(p->sourceFrame,p->sourceCamera,int(p->sourceOptions.domain));
            result.set("scout.first",p->first).set("scout.source_domain",int(p->sourceOptions.domain))
                .set("scout.source_max_iter",p->sourceOptions.maxIter).set("scout.classified_max_iter",p->classifiedLimit)
                .set("scout.source_span",p->sourceCamera.view.span)
                .setVector("scout.source_origin",actual.c0.v,dimension).setVector("scout.source_x",actual.e1.v,dimension)
                .setVector("scout.source_y",actual.e2.v,dimension).setVector("scout.source_q0",p->sourceFrame.q0.v,dimension)
                .setVector("scout.source_u",p->sourceFrame.u.v,dimension);
        }
        return result;
    }
    navigation_io::Snapshot snapshot()const{return snapshot(state,pool,ready);}
    void writeParameters(const std::filesystem::path& path,const navigation_io::Snapshot& value,const std::string& event,uint64_t seq){
        const int64_t utc=std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
        std::deque<navigation_io::Entry> entries{{seq,utc,event,value.serialize()}};
        navigation_io::atomicWrite(path,navigation_io::serializeEntries(entries,true,0));
    }
    void record(const std::string& event,const navigation_io::Snapshot& value){
        recorder->record(event,value);++sequence;
        if(!recorder->error().empty())throw std::runtime_error(recorder->error());
        writeParameters(latestPath,value,event,sequence);
    }
    void commit(ExplorerSession next,PoolRef population,const std::string& event){
        auto undo=undoStates;auto redo=std::deque<ScoutVersion>{};undo.push_back({state,pool});
        trimMemory(population,undo,redo,marks);const auto value=snapshot(next,population,false);
        record(event,value);state=std::move(next);pool=std::move(population);undoStates=std::move(undo);redoStates=std::move(redo);ready=false;
    }
    void restore(bool redo){
        auto undoCopy=undoStates,redoCopy=redoStates;
        auto& from=redo?redoCopy:undoCopy;auto& to=redo?undoCopy:redoCopy;
        if(from.empty())throw std::invalid_argument(redo?"Nothing to redo":"Nothing to undo");
        ScoutVersion target=from.back();from.pop_back();to.push_back({state,pool});
        trimMemory(target.pool,undoCopy,redoCopy,marks);
        record(redo?"redo":"undo",snapshot(target.state,target.pool,false));
        state=std::move(target.state);pool=std::move(target.pool);undoStates=std::move(undoCopy);redoStates=std::move(redoCopy);ready=false;
    }
    void chooseColor(ExplorerSession& next,ColorRandom& rng,const std::string& which,const std::string& choice){
        auto& d=next.drawing;
        if(which=="t"||which=="measure"){
            if(choice=="random")rng.measure(d);
            else{d.measure=int(scoutInteger(choice,0,std::size(measureNames)-1,"T measure index"));d.customMeasure=false;}
        }else if(which=="y"||which=="palette"){
            if(choice=="random")rng.palette(d);
            else{d.palette=int(scoutInteger(choice,0,std::size(palettes)-1,"Y palette index"));d.customPalette=false;}
        }else if(which=="u"||which=="axis"||which=="coloraxis"){
            if(choice=="random")rng.axis(d);
            else{d.axis=int(scoutInteger(choice,0,std::size(axisNames)-1,"U color-axis index"));d.customAxis=false;}
        }else throw std::invalid_argument("Color selector must be t, y or u");
    }
    void sourceStatus(std::ostream& out)const{
        if(!pool){out<<"POOL empty; next preview samples the current source.\n";return;}
        const Frame original=samplingFrame(pool->sourceFrame,pool->sourceCamera,int(pool->sourceOptions.domain));
        const Frame current=samplingFrame(state.frame,state.camera,int(state.options.domain));
        const bool same=pool->sourceOptions.domain==state.options.domain&&sameScoutPoint(original.c0,current.c0)&&
            sameScoutPoint(original.e1,current.e1)&&sameScoutPoint(original.e2,current.e2);
        const bool classified=sameClassification(pool->classifiedFrame,pool->classifiedLimit,state.frame,state.options.maxIter);
        out<<"POOL id="<<pool->id<<" candidates="<<pool->count<<" source="<<domainName(pool->sourceOptions.domain)
           <<" first="<<pool->first<<" source_matches_current="<<(same?"yes":"no")
           <<" classification="<<(classified?"current":"pending")<<" frozen="<<state.ui.frozen<<'\n';
        out<<"SOURCE origin:";for(double value:original.c0.v)out<<' '<<value;
        out<<"\nSOURCE x:";for(double value:original.e1.v)out<<' '<<value;
        out<<"\nSOURCE y:";for(double value:original.e2.v)out<<' '<<value;out<<'\n';
        if(!same)out<<"Camera changes reproject this held source. refine adds to that source; fresh stages the current source.\n";
    }
    void conciseStatus(){
        std::cout<<"OK candidates="<<(pool?pool->count:0)<<" source="<<(pool?pool->id:0)<<" frozen="<<state.ui.frozen
            <<" ready="<<ready<<" T="<<measureName(state.drawing,state.frame.dynamics)<<" Y="<<paletteName(state.drawing)
            <<" U="<<colorAxisName(state.drawing,state.frame.dynamics)<<" exposure="<<state.drawing.exposure<<'\n'<<std::flush;
    }
    void preview(const std::vector<std::string>& words,bool additional){
        size_t at=1;
        if(words.size()>1&&(words[1]=="total"||words[1]=="additional")){
            if(words[1]!=(additional?"additional":"total")||words.size()!=3)
                throw std::invalid_argument(additional?"Usage: refine [additional N]":"Usage: preview [total N]");
            ++at;
        }
        if(words.size()>at+1)throw std::invalid_argument(additional?"Usage: refine [additional N]":"Usage: preview [total N]");
        const unsigned old=pool?pool->count:0;
        unsigned amount=(words.size()>at)?unsigned(scoutInteger(words[at],1,maximumCandidates,"candidate count")):
            (additional?state.options.scoutBudget:(old?old:state.options.scoutBudget));
        if(additional&&amount>maximumCandidates-old)throw std::invalid_argument("refine would exceed 262144 retained candidates");
        const unsigned total=additional?old+amount:amount;
        if(total<old)throw std::invalid_argument("preview cannot shrink a held population; use fresh, then preview N");
        if(total>old&&state.options.noGenerate)throw std::invalid_argument("Candidate generation is disabled; fresh explicitly enables it and stages a new source");
        const auto began=Clock::now();std::cout<<"WORK candidates="<<total<<" max_iter="<<state.options.maxIter<<" (unchanged)\n"<<std::flush;
        const auto prepared=sampler.prepare(state,pool,total,nextFirst,nextPoolId);
        if(prepared!=pool){
            const bool newSource=!pool;commit(state,prepared,additional?"sample:refine":"sample:preview");
            nextFirst=std::max(nextFirst,prepared->first+prepared->count);if(newSource)++nextPoolId;
        }
        std::vector<uint32_t> pixels;sampler.render(state,pool,pixels);
        std::filesystem::path imagePath,paramsPath;
        do{
            std::ostringstream name;name<<runStem<<"-view"<<std::setw(4)<<std::setfill('0')<<++imageNumber;
            imagePath=directory/(name.str()+".bmp");paramsPath=directory/(name.str()+".params");
        }while(std::filesystem::exists(imagePath)||std::filesystem::exists(paramsPath));
        const auto value=snapshot(state,pool,true);const std::string event="inspect:"+imagePath.stem().string();
        navigation_io::atomicWrite(imagePath,scoutBitmap(*state.camera.grid,pixels));
        writeParameters(paramsPath,value,event,sequence+1);record(event,value);
        if(!recorder->flush())throw std::runtime_error("Cannot flush scout replay: "+recorder->error());
        const double milliseconds=1000*std::chrono::duration<double>(Clock::now()-began).count();
        const unsigned admitted=renderableCount(pool),contributing=sampler.backend.normalization.contributingPixels();
        unsigned boundCrossed=0,iterationLimit=0,numericalLimit=0;
        for(unsigned i=0;i<pool->count;++i){const auto flags=pool->storage->host[i].flags;
            boundCrossed+=(flags&SeedBoundCrossed)!=0;iterationLimit+=(flags&SeedIterationLimit)!=0;numericalLimit+=(flags&SeedNumericalLimit)!=0;}
        std::ostringstream row;row<<imageNumber<<'\t'<<sequence<<'\t'<<std::setprecision(12)<<elapsed()<<'\t'
            <<milliseconds<<'\t'<<imagePath.filename().string()<<'\t'<<paramsPath.filename().string()<<'\t'
            <<pool->id<<'\t'<<pool->count<<'\t'<<admitted<<'\t'<<boundCrossed<<'\t'<<iterationLimit<<'\t'<<numericalLimit
            <<'\t'<<contributing<<"\t1\t0\t0\n";
        navigation_io::atomicWrite(manifestPath,manifest+row.str());manifest+=row.str();ready=true;
        std::cout<<"READY image="<<imagePath.u8string()<<" params="<<paramsPath.u8string()<<" state="<<sequence
            <<" candidates="<<pool->count<<" renderable="<<admitted<<" radius_crossed="<<boundCrossed
            <<" iteration_limit="<<iterationLimit<<" numerical_limit="<<numericalLimit<<" contributing_pixels="<<contributing
            <<" pending=0 rebuilding=0 elapsed_ms="<<milliseconds<<'\n';
        reportMotion(std::cout,state,pool->storage->host.get(),pool->count);std::cout<<std::flush;
    }
    void mark(const std::string& name){
        auto next=marks;if(!next.count(name)&&next.size()>=maximumMarks)throw std::invalid_argument("Eight marks are retained; unmark NAME before adding another");
        next.insert_or_assign(name,ScoutVersion{state,pool});auto undo=undoStates,redo=redoStates;trimMemory(pool,undo,redo,next);
        const auto value=snapshot();const auto path=directory/(runStem+"-mark-"+name+".params");
        writeParameters(path,value,"mark:"+name,sequence+1);record("mark:"+name,value);
        marks=std::move(next);undoStates=std::move(undo);redoStates=std::move(redo);
        std::cout<<"MARK "<<name<<" params="<<path.u8string()<<" (GPU: --restore "<<path.u8string()<<")\n";
    }
public:
    explicit Runtime(ExplorerSession& session):state(session),directory(std::filesystem::u8path(session.options.scoutDir)){
        if(directory.empty())throw std::runtime_error("CPU scout requires an output directory");
        std::filesystem::create_directories(directory);
        state.options.cpu=true;state.options.cuda=false;state.options.opencl=false;state.ui.animate=false;state.ui.page=0;
        state.camera.grid=std::make_shared<const GridSize>(state.options.scoutWidth,state.options.scoutHeight);
        recorder=std::make_unique<navigation_stream::Recorder>((directory/"sedonibruht-scout").u8string(),snapshot(),"scout-start");
        if(!recorder->flush())throw std::runtime_error("Cannot create scout replay: "+recorder->error());
        runStem=std::filesystem::u8path(recorder->path()).stem().string();
        manifestPath=directory/(runStem+"-manifest.tsv");latestPath=directory/(runStem+"-latest.params");
        manifest="image\tstate\telapsed_s\twork_ms\tbmp\tparams\tsource_id\tcandidates\trenderable\tradius_crossed\titeration_limit\tnumerical_limit\tcontributing_pixels\tready\tpending\trebuilding\n";
        navigation_io::atomicWrite(manifestPath,manifest);writeParameters(latestPath,snapshot(),"scout-start",sequence);
    }
    void help(std::ostream& out)const{
        out<<"CPU SCOUT: commands apply complete parameter changes; no work runs while idle.\n"
            "  preview [total N] | p [N]   Inspect this exact state; default current count or --scout-budget.\n"
            "  refine [additional N]      Add candidates from the SAME original sampling source.\n"
            "  keep                       Freeze the existing population; preview first if empty.\n"
            "  fresh                      Unfreeze and discard it; next preview samples the current source.\n"
            "  preset 1..8                Native scene preset (keeps normal freeze semantics).\n"
            "  domain camera|classic|disk|rect  Native sampling domain.\n"
            "  t INDEX|random             Measure; indices 0..11.\n"
            "  y INDEX|random             Palette; indices 0..5.\n"
            "  u INDEX|random             Color axis; indices 0..4 (exact multiplier uses six tokens).\n"
            "  color t|y|u INDEX|random    Same coloring commands; custom parameters are recorded in full.\n"
            "  coloraxis INDEX|random     Unambiguous alias for U coloring.\n"
            "  exposure VALUE             Absolute positive exposure.\n"
            "  hue|contrast|time 0..255    Native color knobs; mode 0..4; gate on|off.\n"
            "  mark NAME | bookmark NAME  Keep exact parameters and population; write a GPU restore file.\n"
            "  recall NAME | unmark NAME  Recall a mark or release its retained population.\n"
            "  undo | redo                Restore exact parameters AND retained candidates (up to 16).\n"
            "  status | help | quit       EOF also seals the whole-session replay.\n"
            "At most 262144 candidates, 8 marks and 256 MiB of retained populations. Old undo states\n"
            "are evicted first. All attempted c values, including unrendered points, remain available.\n"
            "Camera moves reproject held c values. Unfrozen dynamics stage a fresh population;\n"
            "frozen dynamics reclassify held c values. fresh also clears --no-generate.\n"
            "fresh samples the current camera in camera/image domains; fixed domains use their\n"
            "stored mathematical seed plane. Camera changes never silently replace that plane.\n"
            "Iteration limit, radius, crossing admission and all five native bins are unchanged.\n"
            "A .params file saves native parameters; retained orbit points stay local to this run.\n"
            "A frozen restore can be resumed on GPU with Space. Blank previews are valid results.\n";
        geometryHelp(out);
        out<<"MEASURES";for(size_t i=0;i<std::size(measureNames);++i)out<<" | "<<i<<' '<<measureName(int(i),state.frame.dynamics);
        out<<"\nPALETTES";for(size_t i=0;i<std::size(palettes);++i)out<<" | "<<i<<' '<<palettes[i].name;
        out<<"\nCOLOR AXES";for(size_t i=0;i<std::size(axisNames);++i)out<<" | "<<i<<' '<<colorAxisName(int(i),state.frame.dynamics);out<<'\n';
    }
    bool command(const std::vector<std::string>& words){
        if(words.empty())return true;const auto& verb=words.front();const std::string label=scoutLabel(words);
        if(verb=="quit"||verb=="exit"){scoutArity(words,1,"quit");return false;}
        if(verb=="help"||verb=="?"){scoutArity(words,1,"help");help(std::cout);return true;}
        if(verb=="status"){
            scoutArity(words,1,"status");conciseStatus();sourceStatus(std::cout);reportGeometry(std::cout,state);
            if(pool&&sameClassification(pool->classifiedFrame,pool->classifiedLimit,state.frame,state.options.maxIter))
                reportMotion(std::cout,state,pool->storage->host.get(),pool->count);
            std::cout<<"RETAINED bytes="<<retainedBytes(pool,undoStates,redoStates,marks)<<" undo="<<undoStates.size()
                <<" redo="<<redoStates.size()<<" marks="<<marks.size()<<" replay="<<recorder->path()<<'\n';return true;
        }
        if(verb=="preview"||verb=="p"||verb=="inspect"||verb=="refine"){
            preview(words,verb=="refine");return true;
        }
        if(verb=="mark"||verb=="bookmark"){scoutArity(words,2,"mark NAME");mark(scoutName(words[1]));return true;}
        if(verb=="unmark"){
            scoutArity(words,2,"unmark NAME");const auto name=scoutName(words[1]);auto next=marks;
            if(!next.erase(name))throw std::invalid_argument("Unknown mark: "+name);
            record(label,snapshot());marks=std::move(next);return true;
        }
        if(verb=="recall"){
            scoutArity(words,2,"recall NAME");auto found=marks.find(scoutName(words[1]));
            if(found==marks.end())throw std::invalid_argument("Unknown mark: "+words[1]);
            commit(found->second.state,found->second.pool,label);conciseStatus();return true;
        }
        if(verb=="undo"||verb=="redo"){scoutArity(words,1,"undo | redo");restore(verb=="redo");conciseStatus();return true;}
        ExplorerSession next=state;PoolRef population=pool;ColorRandom rng=random;SessionChange change;
        if(verb=="keep"){
            scoutArity(words,1,"keep");if(!pool)throw std::invalid_argument("preview first to retain a population, then keep");
            next.ui.frozen=true;next.ui.animate=false;
        }else if(verb=="fresh"){
            scoutArity(words,1,"fresh");next.ui.frozen=false;next.options.noGenerate=false;next.ui.animate=false;population.reset();
        }else if(verb=="domain"){
            scoutArity(words,2,"domain camera|classic|disk|rect");
            if(words[1]=="camera")next.options.domain=SampleDomain::CameraPotential;
            else if(words[1]=="classic")next.options.domain=SampleDomain::ClassicDisk;
            else if(words[1]=="disk")next.options.domain=SampleDomain::Disk;
            else if(words[1]=="rect")next.options.domain=SampleDomain::Rectangle;
            else throw std::invalid_argument("domain requires camera, classic, disk or rect");
            prepareSessionDynamics(next.frame,next.options,next.ui.frozen);change.dynamics=true;
        }else if(verb=="preset"){
            scoutArity(words,2,"preset 1..8");SessionController controls(next);
            change=controls.apply({ExplorerAction::Preset,int(scoutInteger(words[1],1,8,"preset"))});
        }else if(verb=="t"||verb=="y"||verb=="coloraxis"||verb=="measure"||verb=="palette"||(verb=="u"&&words.size()==2)){
            scoutArity(words,2,"t|y|u|coloraxis INDEX|random");chooseColor(next,rng,verb,words[1]);change.color=true;
        }else if(verb=="color"){
            scoutArity(words,3,"color t|y|u INDEX|random");chooseColor(next,rng,words[1],words[2]);change.color=true;
        }else if(verb=="exposure"){
            scoutArity(words,2,"exposure VALUE");next.drawing.exposure=scoutReal(words[1],1.e-12,1.e12,"exposure");change.color=true;
        }else if(verb=="hue"||verb=="contrast"||verb=="time"||verb=="mode"){
            scoutArity(words,2,"hue|contrast|time 0..255 | mode 0..4");
            const int value=int(scoutInteger(words[1],0,verb=="mode"?4:255,"color parameter"));
            if(verb=="hue")next.drawing.hue=value;else if(verb=="contrast")next.drawing.contrast=value;
            else if(verb=="time")next.drawing.time=value;else next.drawing.mode=value;change.color=true;
        }else if(verb=="gate"){
            scoutArity(words,2,"gate on|off");if(words[1]!="on"&&words[1]!="off")throw std::invalid_argument("gate requires on or off");
            next.drawing.gate=words[1]=="on";change.color=true;
        }else if(!applyGeometry(next,words,change))throw std::invalid_argument("Unknown scout command: "+verb+" (type help)");
        if(change.dynamics&&!next.ui.frozen)population.reset();
        commit(std::move(next),std::move(population),label);random=rng;conciseStatus();return true;
    }
    int loop(){
        std::cout<<"CPU SCOUT READY replay="<<recorder->path()<<" manifest="<<manifestPath.u8string()
            <<" grid="<<state.camera.grid->width<<'x'<<state.camera.grid->height<<" max_iter="<<state.options.maxIter
            <<" budget="<<state.options.scoutBudget<<"\nType help. No CPU rendering runs between commands.\n"<<std::flush;
        std::string line;bool running=true;
        while(running&&std::getline(std::cin,line)){
            try{running=command(scoutWords(line));}
            catch(const std::invalid_argument& error){std::cout<<"COMMAND_ERROR "<<error.what()<<'\n';}
            std::cout<<std::flush;
        }
        if(std::cin.bad())throw std::runtime_error("Cannot read scout commands");
        const auto value=snapshot();recorder->stop(running?"scout-eof":"scout-quit",value);++sequence;
        if(!recorder->flush())throw std::runtime_error("Cannot seal scout replay: "+recorder->error());
        writeParameters(latestPath,value,"scout-stop",sequence);
        std::cout<<"SCOUT SAVED replay="<<recorder->path()<<" latest="<<latestPath.u8string()<<" states="<<sequence<<'\n'<<std::flush;
        return 0;
    }
};

int run(ExplorerSession& session){Runtime runtime(session);return runtime.loop();}

void selfTest(){
    geometrySelfTest();
    auto require=[](bool value,const char* what){if(!value)throw std::runtime_error(std::string("CPU scout test: ")+what);};
    Options options;options.cpu=true;options.maxIter=64;options.preset=1;options.adaptive=false;
    ExplorerSession state(options,std::nullopt);state.camera.grid=std::make_shared<const GridSize>(32,18);
    ScoutSampler sampler;auto first=sampler.prepare(state,{},256,0,1);
    unsigned rejected=0;for(unsigned i=0;i<first->count;++i)rejected+=first->storage->host[i].escape==0;
    require(rejected>0,"unrendered candidates were not retained");
    const auto original=first->storage->host[0];ExplorerSession changed=state;changed.ui.frozen=true;
    changed.frame.q0.v[2]=.1;prepareSessionDynamics(changed.frame,changed.options,true);
    auto second=sampler.prepare(changed,first,384,999,999);
    require(second->id==first->id&&second->first==first->first,"refine changed original sampling provenance");
    for(unsigned i=0;i<first->count;++i){
        const auto& a=first->storage->host[i];const auto& b=second->storage->host[i];
        require(std::equal(a.point.v,a.point.v+dimension,b.point.v)&&a.weight==b.weight,"reclassification changed a retained c or weight");
        const auto exact=classifySeed(a.point,a.weight,packPoint(changed.frame.q0),changed.frame.dynamics,float(changed.frame.bailout2),changed.options.maxIter,minEscape(changed.frame));
        require(exact.escape==b.escape&&exact.flags==b.flags&&exact.logPotential==b.logPotential,"reclassification differs from the native numerical kernel");
    }
    require(std::equal(original.point.v,original.point.v+dimension,first->storage->host[0].point.v)&&original.escape==first->storage->host[0].escape,
        "published population was modified");
    ScoutVersion saved{state,first};state=changed;PoolRef active=second;state=saved.state;active=saved.pool;
    require(active==first&&state.parameters().serialize()==saved.state.parameters().serialize(),"saved state did not restore exact parameters and population");
    std::vector<uint32_t> pixels;sampler.render(state,active,pixels);
    require(pixels.size()==32u*18u&&scoutBitmap(*state.camera.grid,pixels).substr(0,2)=="BM","bounded CPU preview failed");
    std::cout<<"CPU scout immutable population, retained unrendered candidates, native reclassification, refinement and restore: PASS\n";
}

} // namespace cpu_scout

#ifndef SEDONIBRUHT_NO_SDL
struct MenuHit{SDL_Rect rect;ExplorerCommand command;MenuControl control=MenuControl::Button;int page=0;};
static void drawControlPages(SDL_Renderer* renderer,int page,const Frame& f,const Reproject& r,
        const DrawParams& draw,bool frozen,std::vector<MenuHit>& hits,const std::string& status,int selectedKnob=0,const navigation_replay::Player* replay=nullptr,
        OrbitRenderOrder renderOrder=OrbitRenderOrder::Relevant,bool clipRecording=false){
    int width=1000,height=700;SDL_GetRendererOutputSize(renderer,&width,&height);
    SDL_SetRenderDrawColor(renderer,8,13,23,255);SDL_RenderClear(renderer);hits.clear();
    const float zoom=std::min(width/1000.f,height/700.f);
    const int ox=int((width/zoom-1000)*.5f),oy=int((height/zoom-700)*.5f);
    SDL_RenderSetScale(renderer,zoom,zoom);
    auto rect=[&](int x,int y,int w,int h,int cr,int cg,int cb){
        SDL_Rect box{ox+x,oy+y,w,h};SDL_SetRenderDrawColor(renderer,cr,cg,cb,255);SDL_RenderFillRect(renderer,&box);
    };
    auto text=[&](int x,int y,const std::string& value,int size=2){drawText(renderer,ox+x,oy+y,value,size);};
    auto line=[&](double x,double y,double xx,double yy,int cr=85,int cg=200,int cb=220){
        SDL_SetRenderDrawColor(renderer,cr,cg,cb,255);
        SDL_RenderDrawLine(renderer,ox+int(std::lround(x)),oy+int(std::lround(y)),ox+int(std::lround(xx)),oy+int(std::lround(yy)));
    };
    auto arrow=[&](double x,double y,double xx,double yy,int cr=85,int cg=200,int cb=220){
        line(x,y,xx,yy,cr,cg,cb);const double a=std::atan2(yy-y,xx-x),len=9.;
        line(xx,yy,xx-len*std::cos(a-.5),yy-len*std::sin(a-.5),cr,cg,cb);
        line(xx,yy,xx-len*std::cos(a+.5),yy-len*std::sin(a+.5),cr,cg,cb);
    };
    auto arc=[&](double x,double y,double rad,double a,double b){
        double xx=x+rad*std::cos(a),yy=y+rad*std::sin(a);
        for(int k=1;k<=40;++k){const double t=a+(b-a)*k/40,tx=x+rad*std::cos(t),ty=y+rad*std::sin(t);line(xx,yy,tx,ty,242,184,94);xx=tx;yy=ty;}
        const double t=b-(b>a?.12:-.12);arrow(x+rad*std::cos(t),y+rad*std::sin(t),xx,yy,242,184,94);
    };
    using A=ExplorerAction;
    auto button=[&](int x,int y,int w,const std::string& label,ExplorerCommand command,bool active=false){
        rect(x,y,w,34,active?28:22,active?82:34,active?91:53);text(x+10,y+10,label,1);
        hits.push_back({{int((ox+x)*zoom),int((oy+y)*zoom),int(w*zoom),int(34*zoom)},command});
    };
    auto number=[](double value,int precision=2){std::ostringstream out;out<<std::fixed<<std::setprecision(precision)<<value;return out.str();};
    text(24,24,std::string("SEDONIBRUHT ")+BRUHT_VERSION,3);
    text(24,62,page==1?"CONTROLS / CLICK A SETTING":"NAVIGATION / VIEW + TWIST",2);
    if(clipRecording){rect(704,66,272,22,112,24,36);text(712,72,"REPLAY REC   CTRL+SHIFT+D STOP",1);}
    button(624,24,118,page==1?"CONTROLS":"TAB X2 CONTROLS",{A::Page,1},page==1);
    button(752,24,118,page==2?"NAVIGATION":"TAB NAVIGATION",{A::Page,2},page==2);
    button(880,24,96,"ESC VIEW",{A::Page,0});
    if(page==1){
        rect(24,108,460,390,16,25,40);rect(508,108,468,390,16,25,40);
        text(42,128,"MOUSE EDITS",2);
        button(230,120,110,"VIEW",{A::TwistMode,-1},!r.twistMode);
        button(352,120,112,"TWIST",{A::TwistMode,1},r.twistMode);
        text(42,158,"R: VIEW / TWIST   TAB: TWIST STRENGTH / DIRECTION",1);
        const std::vector<std::pair<std::string,std::string>> controls={
            {"LEFT DRAG","PAN"},{"RIGHT DRAG",r.twistMode?"TWIST DIRECTION":"TURN VIEW"},
            {"MIDDLE DRAG",r.twistMode?"HORIZONTAL: THIRD TURN":"SCREEN ROLL"},
            {"CTRL + LEFT","SCREEN ROLL"},{"WHEEL",r.twistMode?"TWIST STRENGTH":"ZOOM AT CURSOR"},
            {"W / S","FORWARD / BACK"},{"A / D","STRAFE LEFT / RIGHT"},{"Q / E","DOWN / UP"},
            {"CTRL / ALT",r.twistMode?"OTHER DIRECTION PAIRS":"OTHER AXIS PAIRS"},{"SHIFT","50 TIMES FINER"},
            {"BACKQUOTE","NEXT BANK"},{"K","BACKSPAWN Q0"}
        };
        int y=172;for(const auto& row:controls){text(42,y,row.first,1);text(223,y,row.second,1);y+=24;}
        button(42,463,422,"CTRL+R  REVERSE PLAYBACK",{A::Reverse});
        text(528,128,"DISPLAY",2);
        button(692,120,260,std::string("CTRL+B BLOCKS: ")+orbitRenderOrderName(renderOrder),{A::RenderOrder});
        text(528,158,"ORDER: RAM WHILE MOVING; DISK WHEN STILL",1);
        const int values[]={draw.hue,draw.contrast,draw.time};const char* labels[]={"HUE","CONTRAST","TIME WEIGHT"};
        for(int k=0;k<3;++k){
            int y=172+49*k;const bool selected=k==selectedKnob;
            text(528,y+10,selected?"["+std::string(labels[k])+"]":labels[k],1);
            button(716,y,40,"- [",{A::Knob,k,-1},selected);
            text(775,y+10,std::to_string(values[k]),1);button(904,y,48,"+ ]",{A::Knob,k,1},selected);
        }
        text(528,310,"F: SELECT HUE / CONTRAST / TIME   [ / ]: ADJUST",1);
        button(528,327,204,draw.customMeasure?"T  CUSTOM MEASURE":
            "T  "+std::to_string(draw.measure+1)+"/"+std::to_string(std::size(measureNames))+" "+measureName(draw,f.dynamics),{A::Measure});
        button(748,327,204,std::string("Y  PALETTE: ")+paletteName(draw),{A::Palette});
        button(528,372,424,std::string("U  COLOR AXIS: ")+colorAxisName(draw,f.dynamics),{A::ColorAxis});
        text(528,410,"CTRL+T/Y/U: GENERATE MEASURE / PALETTE / AXIS",1);
        button(528,422,204,"MINUS  EXPOSURE -",{A::Exposure,0,-1});button(748,422,204,"= / +  EXPOSURE +",{A::Exposure,0,1});
        static const char* styles[]={"MONO","PALETTE","RELIEF","SPREAD","RELIEF+SPREAD"};
        button(528,463,424,std::string("P  STYLE: ")+styles[draw.mode],{A::Potential});
        button(24,518,220,frozen?"SPACE  RESUME":"SPACE  FREEZE",{A::Freeze},frozen);
        button(268,518,220,"CTRL+D  BOOKMARK",{A::Bookmark});button(512,518,220,"O  RESET CAMERA",{A::ResetCamera});
        button(756,518,220,"CTRL+S  SCREENSHOT",{A::Screenshot});
        if(replay&&replay->controlling()){
            button(24,560,220,replay->finished()?"REPLAY COMPLETE":replay->paused()?"CTRL+SPACE  PLAY":"CTRL+SPACE  PAUSE",
                {replay->finished()?A::None:A::ReplayPause},replay->paused());
            button(256,560,160,"CTRL+-  SLOWER",{A::ReplayRate,0,-1});
            button(428,560,160,"CTRL+=  FASTER",{A::ReplayRate,0,1});
            button(600,560,172,"TAKE OVER",{A::ReplayTakeover});
            button(784,560,192,clipRecording?"CTRL+SHIFT+D STOP":"CTRL+SHIFT+D RECORD",{A::RecordReplay},clipRecording);
        }else{
            button(24,560,300,clipRecording?"CTRL+SHIFT+D  STOP CLIP":"CTRL+SHIFT+D  START CLIP",{A::RecordReplay},clipRecording);
            text(350,562,"9/0 Q0 REAL   ALT+9/0 Q0 IMAGINARY",1);
            text(350,582,"CTRL+G AUDIO COLOR   CTRL+P FULL PROJECTION",1);
        }
        const char* names[]={"CLASSIC","QUAT","CORE 8","CANONICAL","ZERO","E8","NEAR ZERO","FAN"};
        for(int k=0;k<8;++k)button(24+121*k,602,111,"F"+std::to_string(k+1)+" "+names[k],{A::Preset,k+1});
    }else{
        text(24,114,"MOUSE EDITS",2);
        button(196,104,112,"VIEW",{A::TwistMode,-1},!r.twistMode);
        button(320,104,112,"TWIST",{A::TwistMode,1},r.twistMode);
        text(456,109,"R SWITCHES VIEW / TWIST MOUSE CONTROLS",1);
        text(456,129,"VIEW MODE KEEPS YOUR CURRENT TWIST STRENGTH",1);
        rect(24,164,420,464,16,25,40);rect(468,164,508,464,16,25,40);
        text(42,182,"VIEW + HIDDEN DIRECTIONS",2);
        for(int k=0;k<4;++k)button(42+(k%2)*202,214+(k/2)*42,188,
            "CTRL+"+std::to_string(k+1)+"  "+navigationBankName(k),{A::Bank,k},r.bank==k);
        text(42,304,"CORE + TRANSVERSE COVER ALL 14 HIDDEN AXES",1);
        text(42,322,"BANKS SELECT CAMERA TRAVEL DIRECTIONS",1);
        text(42,340,"PAIRS: PLAIN 1/2  CTRL 3/4  ALT 5/6  CTRL+ALT 7",1);
        rect(42,362,188,174,19,32,50);rect(244,362,188,174,19,32,50);
        text(56,376,"TURN VIEW",1);
        const int x=132,y=450;
        arrow(x,y,x+59,y);arrow(x,y,x,y-47);arrow(x,y,x-41,y+36,129,142,240);
        text(x+65,y-3,"X",1);text(x-2,y-60,"Y",1);text(x-67,y+43,"HIDDEN",1);
        arc(x,y,35,-.2,2.05);
        text(56,516,"RIGHT DRAG IN VIEW MODE",1);
        text(258,376,"ROLL SCREEN",1);
        const int cx=338,cy=450;
        for(int k=0;k<4;++k){const double a=.25+PI*.5*k,b=.25+PI*.5*(k+1);
            line(cx+42*std::cos(a),cy+42*std::sin(a),cx+42*std::cos(b),cy+42*std::sin(b),129,142,240);}
        arrow(cx-58,cy,cx+58,cy);arrow(cx,cy+45,cx,cy-45);arc(cx,cy,53,-2.6,-.5);
        text(258,516,"CTRL+LEFT / VIEW MIDDLE",1);
        text(42,554,"WASD MOVE   Q/E DOWN/UP   SHIFT FINE",1);
        text(42,572,"LEFT DRAG PANS; CTRL+LEFT ROLLS",1);
        button(42,590,172,"CTRL+BACKQUOTE MAP",{A::UnitMap});
        button(226,590,202,"CTRL+ALT+BACKQUOTE SIGNS",{A::UnitSigns});

        text(486,182,"TWIST THE DYNAMICS",2);
        text(486,220,"STRENGTH",2);
        text(824,220,number(r.twistAngle*180/PI,1)+" DEG",2);
        const int sx=500,sy=266,sw=445;
        rect(sx,sy-3,sw,7,42,56,76);
        const double fraction=std::clamp(r.twistAngle/(PI*.5),0.,1.);
        const int knob=sx+int(std::lround((sw-1)*fraction));
        rect(sx,sy-3,std::max(1,knob-sx+1),7,65,177,190);
        for(int k=0;k<=6;++k)line(sx+(sw-1)*k/6.,sy+7,sx+(sw-1)*k/6.,sy+11,101,116,139);
        rect(knob-5,sy-10,11,21,230,240,251);
        hits.push_back({{int((ox+sx)*zoom),int((oy+sy-14)*zoom),std::max(1,int(sw*zoom)),std::max(1,int(29*zoom))},
            {},MenuControl::TwistStrength});
        text(486,288,"0 DEG - IDENTITY",1);text(752,288,"DRAG TO SET",1);text(908,288,"90 DEG",1);
        button(486,309,112,"0 DEG RESET",{A::TwistAngle,0,0});
        button(610,309,112,"20 DEG START",{A::TwistAngle,0,20*PI/180});
        button(734,309,104,"ALT+[ LESS",{A::TwistStrength,0,-1});
        button(850,309,108,"ALT+] MORE",{A::TwistStrength,0,1});
        const bool identity=std::abs(r.twistAngle)<1.e-12;
        rect(486,355,472,44,identity?75:20,identity?49:63,identity?28:65);
        text(498,362,identity?"IDENTITY - ADD STRENGTH":"TWIST ACTIVE",2);
        text(498,384,"DIRECTION IS SAVED EVEN AT 0 DEG",1);
        rect(486,409,472,145,12,21,35);
        text(500,418,"DIRECTION PAD / COMPONENT READOUTS",1);
        static constexpr int units[]={1,8,9,10};
        for(int k=0;k<4;++k){
            const int y=440+27*k,mid=713,half=147;
            const double v=std::clamp(r.twistDirection[k],-1.,1.);
            text(500,y,"E"+std::to_string(units[k]),1);
            rect(mid-half,y+2,half*2+1,5,38,52,73);
            const int end=mid+int(std::lround(half*v));
            rect(std::min(mid,end),y+1,std::max(1,std::abs(end-mid)),7,v<0?223:74,v<0?156:198,v<0?86:218);
            line(mid,y-2,mid,y+10,181,194,216);
            const double shown=std::abs(v)<.0005?0:v;
            text(880,y,(shown>=0?"+":"")+number(shown,3),1);
        }
        hits.push_back({{int((ox+486)*zoom),int((oy+409)*zoom),std::max(1,int(472*zoom)),std::max(1,int(145*zoom))},
            {},MenuControl::TwistDirection});
        text(486,568,"PAD: LEFT/RIGHT XY; MIDDLE HORIZONTAL",1);
        text(486,589,"CANVAS: RIGHT XY / MIDDLE HORIZONTAL",1);
        text(486,610,"WHEEL: STRENGTH   SHIFT: FINER   LEFT: PAN",1);
    }
    text(24,644,replay&&replay->controlling()?replay->status()+"   TAB HOLDS TIME; NAVIGATION TAKES OVER":
        "SHIFT: REVERSE T/Y/U, BANK AND UNIT CYCLES; FINER ADJUSTMENTS   CTRL+R: REVERSE ORBITS",1);
    text(24,660,"TAB: NEXT PAGE   ESC: VIEW   "+std::string(dynamicsKernelName(f.dynamics))+" / "+std::to_string(f.dynamics.dimension)+"D / "+dynamicsPrecisionName(f.dynamics),1);
    if(!status.empty())text(520,660,status.substr(0,73),1);
    for(auto& hit:hits)hit.page=page;
    SDL_RenderSetScale(renderer,1,1);
}

// Keep the editing mode and actual strength together. A view-mode selection
// changes the mouse controls only; the multiplier remains visible and active.
static void drawTwistOverlay(SDL_Renderer* renderer,const Frame&,const Reproject& r,
        const SDL_Rect& image,std::vector<MenuHit>& hits){
    if(image.w<240||image.h<180)return;
    using A=ExplorerAction;
    constexpr int panelWidth=372;
    const int panelHeight=r.twistMode?224:56;
    float scale=std::clamp(std::min(image.w/1000.f,image.h/700.f),.8f,2.5f);
    scale=std::min(scale,std::min((image.w-16.f)/panelWidth,(image.h-16.f)/panelHeight));
    const int ox=int((image.x+image.w-10)/scale)-panelWidth;
    const int oy=int((image.y+image.h-10)/scale)-panelHeight;
    SDL_RenderSetScale(renderer,scale,scale);
    auto rect=[&](int x,int y,int w,int h,int red,int green,int blue){
        SDL_Rect box{ox+x,oy+y,w,h};SDL_SetRenderDrawColor(renderer,red,green,blue,255);SDL_RenderFillRect(renderer,&box);
    };
    auto text=[&](int x,int y,const std::string& value,int size=1){drawText(renderer,ox+x,oy+y,value,size);};
    auto hit=[&](int x,int y,int w,int h,ExplorerCommand command,MenuControl control=MenuControl::Button){
        hits.push_back({{int((ox+x)*scale),int((oy+y)*scale),std::max(1,int(w*scale)),std::max(1,int(h*scale))},command,control});
    };
    auto button=[&](int x,int y,int w,int h,const std::string& value,ExplorerCommand command,bool active=false){
        rect(x,y,w,h,active?28:26,active?82:38,active?91:57);
        text(x+8,y+(h-7)/2,value);hit(x,y,w,h,command);
    };
    std::ostringstream angle;angle<<std::fixed<<std::setprecision(1)<<r.twistAngle*180/PI;
    rect(0,0,panelWidth,panelHeight,10,17,28);
    rect(0,0,3,panelHeight,r.twistMode?79:75,r.twistMode?199:105,r.twistMode?214:145);
    button(10,10,78,30,"VIEW",{A::TwistMode,-1},!r.twistMode);
    button(98,10,84,30,"TWIST",{A::TwistMode,1},r.twistMode);
    if(r.twistMode){
        text(202,11,angle.str()+" DEG",2);text(202,32,"R: VIEW / TWIST",1);
        const bool identity=std::abs(r.twistAngle)<1.e-12;
        text(12,51,identity?"IDENTITY - DRAG STRENGTH OR PICK 20":"TWIST ACTIVE - DRAG TO CHANGE STRENGTH");
        constexpr int sx=14,sy=83,sw=230;
        rect(sx,sy-3,sw,7,43,58,78);
        const int knob=sx+int(std::lround((sw-1)*std::clamp(r.twistAngle/(PI*.5),0.,1.)));
        rect(sx,sy-3,std::max(1,knob-sx+1),7,65,177,190);rect(knob-4,sy-9,9,19,231,242,251);
        hit(sx,sy-14,sw,29,{},MenuControl::TwistStrength);
        button(258,68,44,30,"0 DEG",{A::TwistAngle,0,0});
        button(310,68,50,30,"20 DEG",{A::TwistAngle,0,20*PI/180});
        text(14,104,"0");text(226,104,"90");
        text(12,119,"DIRECTION PAD / COMPONENT READOUTS");
        rect(10,132,352,51,12,23,37);
        static constexpr int units[]={1,8,9,10};
        for(int k=0;k<4;++k){
            const int left=18+(k%2)*180,y=140+(k/2)*25,mid=left+78,half=40;
            const double value=std::clamp(r.twistDirection[k],-1.,1.);
            const int end=mid+int(std::lround(half*value));
            text(left,y,"E"+std::to_string(units[k]));
            rect(mid-half,y+2,2*half+1,5,38,52,73);
            rect(std::min(mid,end),y+1,std::max(1,std::abs(end-mid)),7,
                value<0?223:74,value<0?156:198,value<0?86:218);
            rect(mid,y-1,1,10,181,194,216);
            const double shown=std::abs(value)<.005?0:value;
            std::ostringstream number;number<<(shown>=0?"+":"")<<std::fixed<<std::setprecision(2)<<shown;
            text(left+126,y,number.str());
        }
        hit(10,118,352,65,{},MenuControl::TwistDirection);
        text(12,192,"RIGHT: STEER XY   MIDDLE: HORIZONTAL");
        text(12,210,"WHEEL: STRENGTH   SHIFT: FINE   LEFT: PAN");
    }else{
        text(198,12,"TWIST "+angle.str()+" DEG");
        text(198,31,"R: VIEW / TWIST");
    }
    // A label/background click belongs to this control, never to camera pan.
    hit(0,0,panelWidth,panelHeight,{});
    SDL_RenderSetScale(renderer,1,1);
}


// SDL is an adapter here: it converts device events into the same commands used
// by the menus, and gives each accepted event its own post-change history entry.
class InputRouter {
    static constexpr unsigned maximumEventsPerFrame=64;
    static constexpr double maximumInputMilliseconds=4.;
    SessionController& controller;
    ExplorerSession& state;
    SDL_Window* window;
    SDL_Renderer* renderer;
    RadialCursor& cursor;
    const std::vector<MenuHit>& menu;
    std::function<bool(const SessionChange&,unsigned)> apply;
    std::function<void(const std::string&)> record;
    std::function<bool()> replayAvailable;
    std::function<void()> takeover;
    int button=0,lastX=0,lastY=0;
    ControlCapture controlDrag;
    bool centerScrub=false;
    unsigned modifiers=0;
    FlightKeyboard flightKeyboard;
    Clock::time_point lastRelease{};
    ScreenPoint screenPoint(int x,int y)const {
        int w=1,h=1;SDL_GetWindowSize(window,&w,&h);
        const auto& grid=*state.camera.grid;
        const auto out=displayRect(renderer);
        const auto area=DisplaySettings::imageArea(out.w,out.h,grid);
        return {((double(x)*out.w/std::max(1,w)-area.x)/area.w-.5)*grid.width/grid.shortSide,
                ((double(y)*out.h/std::max(1,h)-area.y)/area.h-.5)*grid.height/grid.shortSide};
    }
    std::pair<int,int> outputPoint(int x,int y)const {
        int rw=1,rh=1,ww=1,wh=1;SDL_GetRendererOutputSize(renderer,&rw,&rh);SDL_GetWindowSize(window,&ww,&wh);
        return {int(double(x)*rw/std::max(1,ww)),int(double(y)*rh/std::max(1,wh))};
    }
    const MenuHit* hitAt(int x,int y)const {
        // H can hide the overlay before this input batch reaches a redraw.
        if(!state.ui.page&&!state.ui.navVisible)return nullptr;
        for(const auto& hit:menu)if(hit.page==state.ui.page&&x>=hit.rect.x&&y>=hit.rect.y&&
            x<hit.rect.x+hit.rect.w&&y<hit.rect.y+hit.rect.h)return &hit;
        return nullptr;
    }
    bool moveControl(int x,int y){
        bool bookmarked=false;
        if(controlDrag.control==MenuControl::TwistStrength){
            const double angle=controlDrag.strength(x,modifiers,state.camera.twistAngle);
            bookmarked=dispatch({ExplorerAction::TwistAngle,0,angle,modifiers});
        }else if(controlDrag.control==MenuControl::TwistDirection){
            const auto from=controlDrag.point(controlDrag.lastX,controlDrag.lastY),to=controlDrag.point(x,y);
            const int turn=controlDrag.button==SDL_BUTTON_MIDDLE?SDL_BUTTON_MIDDLE:SDL_BUTTON_RIGHT;
            apply(controller.twistDrag(turn,modifiers,from,to,controlDrag.centerScrub),modifiers);
        }
        controlDrag.lastX=x;controlDrag.lastY=y;return bookmarked;
    }
    bool dispatch(ExplorerCommand command) {
        using A=ExplorerAction;
        switch(command.action){
        case A::None:case A::Quit:case A::Page:case A::NextPage:case A::NextKnob:
        case A::NavigationHud:case A::MemoryHud:case A::HudPage:case A::Bookmark:case A::RecordReplay:
        case A::Screenshot:case A::Fullscreen:case A::ReplayPause:case A::ReplayRate:case A::RenderOrder:break;
        default:takeover();break;
        }
        const auto change=controller.apply(command);
        if(command.action==A::NavigationHud&&!state.ui.navVisible&&controlDrag.active()&&controlDrag.page==0)
            controlDrag.cancel(); // A hidden live control must stop owning the pointer.
        if(command.action==A::TwistStrength&&controlDrag.active()&&controlDrag.control==MenuControl::TwistStrength)
            controlDrag.anchorStrength(state.camera.twistAngle,command.modifiers);
        if(change.cancelDrag){cancelDrag();flightKeyboard.blockHeld(SDL_GetKeyboardState(nullptr));}
        return apply(change,command.modifiers);
    }
public:
    InputRouter(SessionController& controller,ExplorerSession& state,SDL_Window* window,
                SDL_Renderer* renderer,RadialCursor& cursor,const std::vector<MenuHit>& menu,
                std::function<bool(const SessionChange&,unsigned)> apply,
                std::function<void(const std::string&)> record,std::function<bool()> replayAvailable=[](){return false;},
                std::function<void()> takeover=[](){}):
        controller(controller),state(state),window(window),renderer(renderer),cursor(cursor),
        menu(menu),apply(std::move(apply)),record(std::move(record)),replayAvailable(std::move(replayAvailable)),
        takeover(std::move(takeover)),modifiers(SDL_GetModState()){}
    bool dragging()const{return button!=0||controlDrag.active();}
    FlightIntent flight()const{return flightKeyboard.read(SDL_GetKeyboardState(nullptr),SDL_GetModState(),state.ui.page!=0);}
    bool recentlyReleased()const{return milliseconds(lastRelease)<150.;}
    void cancelDrag(){button=0;controlDrag.cancel();}
    void pump() {
        const auto started=Clock::now();
        SDL_Event event;unsigned count=0;
        // Leave queued events intact when the frame's input budget is spent.
        // A high-rate pointer cannot monopolize rendering or escape handling.
        while(count<maximumEventsPerFrame&&milliseconds(started)<maximumInputMilliseconds&&SDL_PollEvent(&event)){
            cursor.input(event);
            if(controlDrag.active()&&controlDrag.page!=state.ui.page)controlDrag.cancel();
            if(event.type==SDL_MOUSEMOTION&&!dragging())continue; // Hover has no state/history mutation.
            ++count;bool bookmarked=false;
            std::string gesture;
            if(event.type==SDL_KEYDOWN||event.type==SDL_KEYUP)
                gesture=std::string(event.type==SDL_KEYDOWN?"key-down:":"key-up:")+SDL_GetKeyName(event.key.keysym.sym);
            else if(event.type==SDL_MOUSEBUTTONDOWN||event.type==SDL_MOUSEBUTTONUP)
                gesture=std::string(event.type==SDL_MOUSEBUTTONDOWN?"button-down:":"button-up:")+std::to_string(event.button.button);
            else if(event.type==SDL_MOUSEWHEEL)gesture="wheel";
            else if(event.type==SDL_MOUSEMOTION&&dragging())gesture=controlDrag.active()?
                (controlDrag.control==MenuControl::TwistStrength?"drag:twist-strength":"drag:twist-direction"):"drag";
            if(event.type==SDL_KEYDOWN||event.type==SDL_KEYUP){
                const unsigned next=event.key.keysym.mod;
                if(button&&modifierSlot(next)!=modifierSlot(modifiers)){
                    const auto start=screenPoint(lastX,lastY);
                    centerScrub=std::hypot(start.x,start.y)<rollCenterRadius;
                }
                if(controlDrag.active()&&modifierSlot(next)!=modifierSlot(modifiers))controlDrag.rebase();
                modifiers=next;
                if(event.type==SDL_KEYUP||!event.key.repeat)
                    flightKeyboard.key(event.key.keysym.scancode,event.type==SDL_KEYDOWN,next,state.ui.page!=0);
            }
            if(event.type==SDL_WINDOWEVENT&&event.window.event==SDL_WINDOWEVENT_FOCUS_LOST){cancelDrag();modifiers=0;flightKeyboard.focus(false);}
            if(event.type==SDL_WINDOWEVENT&&event.window.event==SDL_WINDOWEVENT_FOCUS_GAINED){modifiers=SDL_GetModState();flightKeyboard.focus(true);}
            if(event.type==SDL_WINDOWEVENT&&(event.window.event==SDL_WINDOWEVENT_RESIZED||event.window.event==SDL_WINDOWEVENT_SIZE_CHANGED))cancelDrag();
            if(event.type==SDL_QUIT)bookmarked=dispatch({ExplorerAction::Quit});
            else if(event.type==SDL_KEYDOWN&&!event.key.repeat){
                const int scan=event.key.keysym.scancode;
                const auto physical=FlightKeyboard::symbol(scan),key=physical?physical:event.key.keysym.sym;
                if(flightKeyboard.canTakeOver(scan,event.key.keysym.mod,state.ui.page!=0))takeover();
                bookmarked=dispatch(keyboardCommand(key,event.key.keysym.mod,state.ui.page,replayAvailable()));
            }
            else if(event.type==SDL_MOUSEBUTTONDOWN){
                const int pressed=event.button.button;
                const auto point=outputPoint(event.button.x,event.button.y);
                const auto* hit=hitAt(point.first,point.second);
                if(controlDrag.active()){} // Another button cannot steal a captured control.
                else if(hit){
                    button=0;
                    if(hit->control==MenuControl::Button){
                        if(pressed==SDL_BUTTON_LEFT){auto command=hit->command;command.modifiers=modifiers;bookmarked=dispatch(command);}
                    }else if(controlDrag.begin(hit->control,pressed,state.ui.page,hit->rect.x,hit->rect.y,
                                hit->rect.w,hit->rect.h,point.first,point.second)){
                        takeover();
                        if(controlDrag.control==MenuControl::TwistStrength){
                            controlDrag.startStrength(state.camera.twistAngle,modifiers);
                            bookmarked=moveControl(point.first,point.second);
                        }
                    }
                }else if(!state.ui.page&&(pressed==SDL_BUTTON_LEFT||pressed==SDL_BUTTON_MIDDLE||pressed==SDL_BUTTON_RIGHT)){
                    takeover();button=pressed;lastX=event.button.x;lastY=event.button.y;
                    const auto start=screenPoint(lastX,lastY);centerScrub=std::hypot(start.x,start.y)<rollCenterRadius;
                }
            }else if(event.type==SDL_MOUSEBUTTONUP){
                if(controlDrag.active()){
                    if(event.button.button==controlDrag.button){controlDrag.release(event.button.button);lastRelease=Clock::now();}
                }else if(event.button.button==button){button=0;lastRelease=Clock::now();}
            }else if(event.type==SDL_MOUSEMOTION){
                if(controlDrag.active()){
                    const auto point=outputPoint(event.motion.x,event.motion.y);bookmarked=moveControl(point.first,point.second);
                }else if(button&&!state.ui.page){
                    const auto from=screenPoint(lastX,lastY),to=screenPoint(event.motion.x,event.motion.y);
                    lastX=event.motion.x;lastY=event.motion.y;
                    apply(controller.drag(button,modifiers,from,to,centerScrub),modifiers);
                }
            }else if(event.type==SDL_MOUSEWHEEL){
                int x=0,y=0;
#if SDL_VERSION_ATLEAST(2,26,0)
                x=event.wheel.mouseX;y=event.wheel.mouseY;
#else
                SDL_GetMouseState(&x,&y);
#endif
                double ticks=event.wheel.y;
#if SDL_VERSION_ATLEAST(2,0,18)
                if(event.wheel.preciseY!=0)ticks=event.wheel.preciseY;
#endif
                if(event.wheel.direction==SDL_MOUSEWHEEL_FLIPPED)ticks=-ticks;
                const auto output=outputPoint(x,y);const auto* hit=hitAt(output.first,output.second);
                if(controlDrag.active()||(hit&&(hit->control!=MenuControl::Button||(!state.ui.page&&state.camera.twistMode)))){
                    if(ticks!=0)bookmarked=dispatch({ExplorerAction::TwistStrength,0,ticks,modifiers});
                }else if(!state.ui.page&&!hit){
                    const auto point=screenPoint(x,y);const auto& grid=*state.camera.grid;
                    if(std::abs(point.x)<=.5*grid.width/grid.shortSide&&std::abs(point.y)<=.5*grid.height/grid.shortSide){
                        if(ticks!=0)takeover();
                        apply(controller.wheel(modifiers,point,ticks),modifiers);
                    }
                }
            }
            if(!gesture.empty()&&!bookmarked)record(gesture);
        }
    }
};

// SDL lifetime is independent of session state and orbit computation. These
// owners also clean up when an exception leaves the interactive loop.
class SdlDisplay {
    struct Runtime {
        bool audio=false;
        Runtime(){
            SDL_SetMainReady();
            if(SDL_Init(SDL_INIT_VIDEO)!=0)throw std::runtime_error(SDL_GetError());
            audio=SDL_InitSubSystem(SDL_INIT_AUDIO)==0;
            if(!audio)std::cerr<<"SDL audio subsystem unavailable: "<<SDL_GetError()<<"\n";
        }
        ~Runtime(){SDL_Quit();}
    } runtime;
    std::unique_ptr<SDL_Window,decltype(&SDL_DestroyWindow)> windowOwner{nullptr,SDL_DestroyWindow};
    std::unique_ptr<SDL_Renderer,decltype(&SDL_DestroyRenderer)> rendererOwner{nullptr,SDL_DestroyRenderer};
public:
    explicit SdlDisplay(bool preferOpenGL=false){
        windowOwner.reset(SDL_CreateWindow((std::string("Sedonibruht ")+BRUHT_VERSION+" - Sedenion explorer").c_str(),
            SDL_WINDOWPOS_CENTERED,SDL_WINDOWPOS_CENTERED,900,900,
            SDL_WINDOW_RESIZABLE|SDL_WINDOW_ALLOW_HIGHDPI|SDL_WINDOW_FULLSCREEN_DESKTOP));
        if(!windowOwner)throw std::runtime_error(SDL_GetError());
        // CUDA can share an OpenGL pixel buffer with this renderer. Keep the
        // usual renderer choices available on systems without that combination.
        if(preferOpenGL)for(int driver=0;driver<SDL_GetNumRenderDrivers();++driver){
            SDL_RendererInfo info{};
            if(SDL_GetRenderDriverInfo(driver,&info)==0&&info.name&&std::strcmp(info.name,"opengl")==0){
                rendererOwner.reset(SDL_CreateRenderer(windowOwner.get(),driver,SDL_RENDERER_ACCELERATED));break;
            }
        }
        if(!rendererOwner)rendererOwner.reset(SDL_CreateRenderer(windowOwner.get(),-1,SDL_RENDERER_ACCELERATED));
        if(!rendererOwner)rendererOwner.reset(SDL_CreateRenderer(windowOwner.get(),-1,SDL_RENDERER_SOFTWARE));
        if(!rendererOwner)throw std::runtime_error(SDL_GetError());
    }
    SDL_Window* window()const{return windowOwner.get();}
    SDL_Renderer* renderer()const{return rendererOwner.get();}
    bool audioReady()const{return runtime.audio;}
};
using DisplayTexture=std::unique_ptr<SDL_Texture,decltype(&SDL_DestroyTexture)>;

// Only the presentation texture crosses the CUDA/OpenGL boundary. Its packed
// ARGB pixels stay on the GPU; SDL still owns every overlay, menu and capture.
// The PBO also retains the last published image for an explicit screenshot.
#if defined(_WIN32)
#define BRUHT_GL_CALL __stdcall
#else
#define BRUHT_GL_CALL
#endif
class CudaDisplayBridge {
    HostApiTransferStats screenshotTransfers;
#if defined(USE_CUDA) && SDL_VERSION_ATLEAST(2,0,10)
    using Enum=unsigned;using UInt=unsigned;using Int=int;using Size=std::ptrdiff_t;
    enum : Enum { Texture2D=0x0de1,TextureBinding2D=0x8069,ActiveTexture=0x84e0,Texture0=0x84c0,
        UnpackBuffer=0x88ec,UnpackBufferBinding=0x88ef,
        StreamDraw=0x88e0,UnpackAlignment=0x0cf5,UnpackRowLength=0x0cf2,
        UnpackSkipRows=0x0cf3,UnpackSkipPixels=0x0cf4,Bgra=0x80e1,UnsignedByte=0x1401 };
    struct Gl {
        void (BRUHT_GL_CALL *genBuffers)(Int,UInt*)=nullptr;
        void (BRUHT_GL_CALL *deleteBuffers)(Int,const UInt*)=nullptr;
        void (BRUHT_GL_CALL *bindBuffer)(Enum,UInt)=nullptr;
        void (BRUHT_GL_CALL *bufferData)(Enum,Size,const void*,Enum)=nullptr;
        void (BRUHT_GL_CALL *getInteger)(Enum,Int*)=nullptr;
        void (BRUHT_GL_CALL *activeTexture)(Enum)=nullptr;
        void (BRUHT_GL_CALL *bindTexture)(Enum,UInt)=nullptr;
        unsigned char (BRUHT_GL_CALL *isEnabled)(Enum)=nullptr;
        void (BRUHT_GL_CALL *enable)(Enum)=nullptr;
        void (BRUHT_GL_CALL *disable)(Enum)=nullptr;
        void (BRUHT_GL_CALL *pixelStore)(Enum,Int)=nullptr;
        void (BRUHT_GL_CALL *texSubImage)(Enum,Int,Int,Int,Int,Int,Enum,Enum,const void*)=nullptr;
        Enum (BRUHT_GL_CALL *getError)()=nullptr;
        template<class T> static bool load(T& target,const char* name){
            target=reinterpret_cast<T>(SDL_GL_GetProcAddress(name));return target!=nullptr;
        }
        bool load(){return load(genBuffers,"glGenBuffers")&&load(deleteBuffers,"glDeleteBuffers")&&
            load(bindBuffer,"glBindBuffer")&&load(bufferData,"glBufferData")&&load(getInteger,"glGetIntegerv")&&
            load(activeTexture,"glActiveTexture")&&load(bindTexture,"glBindTexture")&&load(isEnabled,"glIsEnabled")&&
            load(enable,"glEnable")&&load(disable,"glDisable")&&
            load(pixelStore,"glPixelStorei")&&load(texSubImage,"glTexSubImage2D")&&load(getError,"glGetError");}
    } gl;
    struct Unavailable:std::runtime_error{using std::runtime_error::runtime_error;};
    SDL_Window* window;
    SDL_Renderer* renderer;
    SDL_GLContext context=nullptr;
    OrbitBackend& backend;
    SDL_Texture* texture=nullptr;
    cudaGraphicsResource* resource=nullptr;
    UInt pbo=0;
    int width=0,height=0;
    bool wanted=false,announced=false,published=false;
    cudaStream_t stream()const{return static_cast<cudaStream_t>(backend.presentationStream());}
    void capability(cudaError_t error,const char* operation){
        if(error==cudaSuccess)return;
        // Registration can be unsupported (for example an integrated display
        // GPU), but a CUDA launch/execution failure must not become a fallback.
        switch(error){
        case cudaErrorNoDevice:case cudaErrorInvalidDevice:case cudaErrorInvalidGraphicsContext:
        case cudaErrorNotSupported:case cudaErrorOperatingSystem:{
            // A failed optional interop call can also set the host thread's
            // CUDA last-error slot. A successful later kernel launch does not
            // clear that slot; leaving it behind would misreport the same
            // interop error as a compute failure at the next launch check.
            // Preflight below has already checked pending compute errors.
            // Consume only this attributable capability error, and propagate
            // any different pending fault instead of concealing it.
            const auto pending=cudaGetLastError();
            if(pending!=cudaSuccess && pending!=error)
                cuda_impl::check(pending,"CUDA after failed OpenGL capability check");
            // A cleared last-error slot does not prove that the context is
            // healthy. Persistent/asynchronous faults must still terminate;
            // only a working display stream may continue with host staging.
            cuda_impl::check(cudaStreamSynchronize(stream()),"CUDA after unavailable OpenGL capability");
            cuda_impl::check(cudaGetLastError(),"CUDA after OpenGL fallback health check");
            throw Unavailable(std::string(operation)+": "+cudaGetErrorString(error));
        }
        default:cuda_impl::check(error,operation);
        }
    }
    void flush(){if(SDL_RenderFlush(renderer)!=0)throw std::runtime_error(std::string("SDL display flush: ")+SDL_GetError());}
    struct TextureBinding {
        Gl& gl;SDL_Texture* texture;Int active=0,binding=0;bool enabled=false,bound=false;
        void restore(){
            gl.activeTexture(Texture0);gl.bindTexture(Texture2D,UInt(binding));
            if(enabled)gl.enable(Texture2D);else gl.disable(Texture2D);
            gl.activeTexture(Enum(active));
        }
        explicit TextureBinding(CudaDisplayBridge& owner):gl(owner.gl),texture(owner.texture){
            owner.flush();
            gl.getInteger(ActiveTexture,&active);gl.activeTexture(Texture0);
            gl.getInteger(TextureBinding2D,&binding);enabled=gl.isEnabled(Texture2D)!=0;
            if(SDL_GL_BindTexture(texture,nullptr,nullptr)!=0){restore();throw Unavailable(std::string("SDL OpenGL texture: ")+SDL_GetError());}
            bound=true;
        }
        ~TextureBinding(){if(bound)SDL_GL_UnbindTexture(texture);restore();}
    };
    struct UnpackState {
        Gl& gl;Int binding=0,alignment=0,rowLength=0,skipRows=0,skipPixels=0;
        explicit UnpackState(Gl& value):gl(value){
            gl.getInteger(UnpackBufferBinding,&binding);gl.getInteger(UnpackAlignment,&alignment);
            gl.getInteger(UnpackRowLength,&rowLength);gl.getInteger(UnpackSkipRows,&skipRows);gl.getInteger(UnpackSkipPixels,&skipPixels);
        }
        ~UnpackState(){
            gl.bindBuffer(UnpackBuffer,UInt(binding));gl.pixelStore(UnpackAlignment,alignment);
            gl.pixelStore(UnpackRowLength,rowLength);gl.pixelStore(UnpackSkipRows,skipRows);gl.pixelStore(UnpackSkipPixels,skipPixels);
        }
    };
    struct Mapping {
        CudaDisplayBridge& owner;void* pointer=nullptr;size_t bytes=0;bool mapped=false;
        explicit Mapping(CudaDisplayBridge& value):owner(value){
            cuda_impl::check(cudaGraphicsMapResources(1,&owner.resource,owner.stream()),"CUDA map display buffer");mapped=true;
            const auto result=cudaGraphicsResourceGetMappedPointer(&pointer,&bytes,owner.resource);
            if(result!=cudaSuccess){cudaGraphicsUnmapResources(1,&owner.resource,owner.stream());mapped=false;cuda_impl::check(result,"CUDA display buffer pointer");}
            if(bytes<size_t(owner.width)*size_t(owner.height)*sizeof(uint32_t)){
                cudaGraphicsUnmapResources(1,&owner.resource,owner.stream());mapped=false;
                throw std::runtime_error("CUDA display buffer is smaller than the image");
            }
        }
        void finish(){
            if(mapped){const auto result=cudaGraphicsUnmapResources(1,&owner.resource,owner.stream());mapped=false;
                cuda_impl::check(result,"CUDA unmap display buffer");}
        }
        ~Mapping(){if(mapped){const auto result=cudaGraphicsUnmapResources(1,&owner.resource,owner.stream());
            if(result!=cudaSuccess)std::fprintf(stderr,"CUDA display cleanup: %s\n",cudaGetErrorString(result));}}
    };
    void checkGl(const char* context){
        const auto error=gl.getError();if(error)throw std::runtime_error(std::string(context)+": OpenGL error "+std::to_string(error));
    }
    void release(){
        published=false;
        if((resource||pbo)&&(SDL_GL_GetCurrentContext()!=context||SDL_GL_GetCurrentWindow()!=window)){
            if(SDL_GL_MakeCurrent(window,context)!=0)throw std::runtime_error(std::string("OpenGL display cleanup context: ")+SDL_GetError());
        }
        if(resource){cuda_impl::check(cudaGraphicsUnregisterResource(resource),"CUDA unregister display buffer");resource=nullptr;}
        if(pbo){gl.deleteBuffers(1,&pbo);pbo=0;}
        texture=nullptr;width=height=0;
    }
public:
    CudaDisplayBridge(SDL_Window* window,SDL_Renderer* renderer,OrbitBackend& backend,bool allowed,bool transferStats=false):
        screenshotTransfers(transferStats),window(window),renderer(renderer),backend(backend),wanted(allowed&&backend.devicePresentation()){}
    ~CudaDisplayBridge(){try{release();}catch(const std::exception& e){std::fprintf(stderr,"Display cleanup: %s\n",e.what());}}
    CudaDisplayBridge(const CudaDisplayBridge&)=delete;CudaDisplayBridge& operator=(const CudaDisplayBridge&)=delete;
    bool active()const{return resource!=nullptr;}
    const char* name()const{return active()?"CUDA/OPENGL":"HOST STAGING";}
    std::string transferReport()const{return screenshotTransfers.report("CUDA_SCREENSHOT_D2H");}
    void configure(SDL_Texture* next,const GridSize& grid){
        release();if(!wanted)return;
        texture=next;width=grid.width;height=grid.height;
        try{
            SDL_RendererInfo info{};
            if(SDL_GetRendererInfo(renderer,&info)!=0||!info.name||std::strcmp(info.name,"opengl")!=0)
                throw Unavailable("the SDL renderer is not OpenGL");
            flush();
            context=SDL_GL_GetCurrentContext();
            if(!context||SDL_GL_GetCurrentWindow()!=window)throw Unavailable("the SDL OpenGL context is not current");
            if(!gl.load())throw Unavailable("OpenGL pixel buffer functions are unavailable");
            TextureBinding textureBinding(*this);
            // Drain completed compute errors before testing an optional graphics
            // capability, so an execution failure is never hidden by fallback.
            cuda_impl::check(cudaStreamSynchronize(stream()),"CUDA before display registration");
            cuda_impl::check(cudaGetLastError(),"CUDA before OpenGL capability check");
            int current=0;cuda_impl::check(cudaGetDevice(&current),"CUDA display device");
            unsigned count=0;int devices[16]{};
            capability(cudaGLGetDevices(&count,devices,16,cudaGLDeviceListAll),"CUDA/OpenGL device pairing");
            count=std::min(count,16u);
            if(std::find(devices,devices+count,current)==devices+count)throw Unavailable("SDL and CUDA use different GPUs");
            UnpackState previous(gl);
            gl.genBuffers(1,&pbo);gl.bindBuffer(UnpackBuffer,pbo);
            gl.bufferData(UnpackBuffer,Size(size_t(width)*size_t(height)*sizeof(uint32_t)),nullptr,StreamDraw);
            checkGl("Create OpenGL display buffer");
            if(!pbo)throw Unavailable("OpenGL did not allocate a display buffer");
            capability(cudaGraphicsGLRegisterBuffer(&resource,pbo,cudaGraphicsRegisterFlagsNone),"CUDA/OpenGL display registration");
            if(!announced){std::cout<<"Display transfer: CUDA/OpenGL (GPU-resident frames; screenshots and recording read back on demand)\n";announced=true;}
        }catch(const Unavailable& e){
            release();wanted=false;
            std::cerr<<"CUDA/OpenGL display unavailable: "<<e.what()<<"; using host staging.\n";
        }
    }
    void publish(const AudioVisual& audio){
        if(!active())throw std::runtime_error("CUDA display is not configured");
        TextureBinding textureBinding(*this);UnpackState previous(gl);
        {Mapping mapping(*this);backend.publishDevice(mapping.pointer,audio);mapping.finish();}
        gl.bindBuffer(UnpackBuffer,pbo);gl.pixelStore(UnpackAlignment,4);gl.pixelStore(UnpackRowLength,0);
        gl.pixelStore(UnpackSkipRows,0);gl.pixelStore(UnpackSkipPixels,0);
        gl.texSubImage(Texture2D,0,0,0,width,height,Bgra,UnsignedByte,nullptr);
        checkGl("Publish CUDA display texture");published=true;
    }
    void readDisplayed(std::vector<uint32_t>& pixels){
        if(!active()||!published)throw std::runtime_error("CUDA screenshot has no displayed frame");
        screenshotTransfers.measure(size_t(width)*size_t(height)*sizeof(uint32_t),[&]{
            flush();pixels.resize(size_t(width)*size_t(height));Mapping mapping(*this);
            cuda_impl::check(cudaMemcpyAsync(pixels.data(),mapping.pointer,pixels.size()*sizeof(uint32_t),cudaMemcpyDeviceToHost,stream()),"CUDA screenshot readback");
            cuda_impl::check(cudaStreamSynchronize(stream()),"CUDA screenshot completion");mapping.finish();
        });
    }
#else
public:
    CudaDisplayBridge(SDL_Window*,SDL_Renderer*,OrbitBackend& backend,bool allowed,bool transferStats=false):screenshotTransfers(transferStats){
        if(allowed&&backend.devicePresentation())std::cerr<<"CUDA/OpenGL display requires SDL 2.0.10 or newer; using host staging.\n";
    }
    bool active()const{return false;}
    const char* name()const{return "HOST STAGING";}
    std::string transferReport()const{return screenshotTransfers.report("CUDA_SCREENSHOT_D2H");}
    void configure(SDL_Texture*,const GridSize&){}
    void publish(const AudioVisual&){throw std::runtime_error("CUDA/OpenGL presentation is unavailable in this build");}
    void readDisplayed(std::vector<uint32_t>&){throw std::runtime_error("CUDA/OpenGL screenshot is unavailable in this build");}
#endif
};
#undef BRUHT_GL_CALL

static int runInteractive(ExplorerSession& session,OrbitPipeline& pipeline,bool restored,const navigation_replay::Clip* clip=nullptr){
    navigation_replay::Player playback(clip,session.options.replayRate);
    auto& opt=session.options;auto& frame=session.frame;auto& rp=session.camera;
    auto& producer=pipeline.producer();auto* backend=&pipeline.backend();
    auto& ui=session.ui;SessionController controller(session);
    auto& projection=pipeline.replay();const auto& snap=pipeline.snapshot();
    const auto& replayCamera=pipeline.camera();
    SdlDisplay display(backend->devicePresentation()&&!opt.hostDisplay);
    auto* window=display.window();auto* renderer=display.renderer();
    const bool audioReady=display.audioReady();
    ViewPresentation presentation;
    std::unique_ptr<MovieRecorder> recorder;
    if(opt.record){
        try{recorder=std::make_unique<MovieRecorder>(window,renderer,opt.recordDir,opt.transferStats);}
        catch(const std::exception& e){std::cerr<<"Recording unavailable: "<<e.what()<<"\n";}
    }
    auto cursor=std::make_unique<RadialCursor>();
    auto present=[&](Clock::time_point frameStart){
        cursor->present(window,renderer);
        if(recorder && presentation.hasShown())recorder->capture(renderer,frameStart);
        SDL_RenderPresent(renderer);
        // Preparing the first image must not consume the opening replay shot
        // or fill a recording with an empty loading screen.
        if(presentation.hasShown() && playback.controlling()&&!playback.started())
            playback.start(navigation_replay::wallMicroseconds());
    };
    DisplayTexture texture(nullptr,SDL_DestroyTexture);
    DisplayTexture specTexture(SDL_CreateTexture(renderer,SDL_PIXELFORMAT_ARGB8888,SDL_TEXTUREACCESS_STREAMING,AUDIO_COLUMNS,SPEC_H),SDL_DestroyTexture);
    // Declared after the textures so CUDA registration is released before SDL
    // destroys its GL context. The bridge never owns an SDL texture.
    CudaDisplayBridge deviceDisplay(window,renderer,*backend,!opt.hostDisplay,opt.transferStats);

    AudioService audioService;
    AudioVisual audio;audio.enabled=audioService.start(audioReady);
    audioService.setProfile(ui.audioProfile);audioService.setSlop(ui.audioSlop);
    audio.color=ui.audioColor;audio.showSpectrogram=ui.audioSpectrum;audio.showNotes=ui.audioNotes;audio.mode=ui.audioMode;
    std::vector<uint32_t> spectrogram;
    uint64_t lastAudioSequence=0, lastAudioHistorySequence=0;
    AudioService::Snapshot hudAudio;
    bool running=true,reverseActive=false;
    const bool restoredFrozen=ui.frozen;
    bool& animate=ui.animate;bool& paused=ui.frozen;paused=opt.noGenerate;
    bool freezeWhenReady=restoredFrozen&&!opt.noGenerate;
    int& controlsScreen=ui.page;
    HudPanel navHud(true),memHud(false);
    navHud.visible=ui.navVisible;memHud.visible=ui.memVisible;
    std::vector<MenuHit> menuHits;
    std::string navigationStatus,shownNavigationStatus;
    auto navigationStatusChanged=Clock::now();
    navigation_io::Journal journal(opt.historyPath,opt.bookmarkPath,2048);
    SessionReplayCapture replayCapture;
    std::vector<uint32_t> pixels;
    std::vector<uint64_t> histogram; // allocated only for the reverse animation
    std::vector<ColorSample> reverseSamples;
    ColorNormalization reverseNormalization;
    HostApiTransferStats imageUploads(opt.transferStats);
    auto uploadImage=[&](SDL_Texture* target,const GridSize& grid,const std::vector<uint32_t>& image){
        return imageUploads.measure(uint64_t(grid.count)*sizeof(uint32_t),[&]{
            return SDL_UpdateTexture(target,nullptr,image.data(),grid.width*4);
        });
    };
    bool hostPixelsCurrent=true;
    FrameContrast deviceContrast{};
    auto saveDisplayedScreenshot=[&](){
        if(!hostPixelsCurrent){deviceDisplay.readDisplayed(pixels);hostPixelsCurrent=true;}
        return screenshot_capture::save(*rp.grid,pixels);
    };
    bool dirtyTexture=true;
    bool depthProbeDirty=true;size_t lastDepthProbe=0;DepthSpan depthSpan;
    auto& draw=session.drawing;DrawParams measuredDraw=draw;
    bool binsChanged=true;
    auto& potentialMode=draw.mode;
    auto& octavePotential=draw.gate;
    int& colorKnob=ui.colorKnob;
    auto priorTick=Clock::now(),lastPrint=priorTick,lastCameraMove=priorTick;
    uint64_t lastTrials=0,lastAccepted=0,lastEpoch=0;double trialsPerSecond=0,admittedPerSecond=0;
    double displayFPS=0;
    bool editedThisFrame=false;
    auto invalidateView=[&]{editedThisFrame=true;pipeline.requestView();lastCameraMove=Clock::now();};
    auto changeEpoch=[&]{
        pipeline.requestDynamics();binsChanged=true;lastCameraMove=Clock::now();
        depthProbeDirty=true;lastDepthProbe=0;dirtyTexture=true;reverseActive=false;
    };
    auto isFullscreen=[&](){return (SDL_GetWindowFlags(window)&SDL_WINDOW_FULLSCREEN)!=0;};
    auto toggleFullscreen=[&](){
        if(SDL_SetWindowFullscreen(window,isFullscreen()?0:SDL_WINDOW_FULLSCREEN_DESKTOP)!=0)
            std::cerr<<"Fullscreen switch failed: "<<SDL_GetError()<<"\n";
    };
    // Automatic 2.7-second reverse pull on Ctrl+R: only real cached trajectories.
    // No inverse square-root branches, line primitives, or user-controllable mode.
    struct ReversePoint {Sedenion q;uint32_t n;};
    struct ReversePath {Seed seed;Frame dynamics;std::vector<ReversePoint> points;};
    std::vector<ReversePath> reversePaths;
    Clock::time_point reverseStart{};
    constexpr double ReverseSeconds=2.7;
    auto beginReverseClear=[&](){
        reversePaths.clear();
        auto current=producer.snapshot();
        const uint64_t total=current.size(),take=std::min<uint64_t>(192,total);
        for(uint64_t k=0;k<take;++k){
            size_t slot=k*total/take;Seed seed{};bool found=false;Frame dynamics=pipeline.frame();
            for(auto& b:current.blocks){
                if(slot<b.count){found=b.inspect(*backend,unsigned(slot),1,&seed);break;}
                slot-=b.count;
            }
            if(!found)continue;
            const Sedenion c=parameter(seed);
            Sedenion q=dynamics.q0;
            ReversePath path{seed,dynamics,{}};
            const uint32_t step=std::max<uint32_t>(1,seed.escape/192);
            for(uint32_t n=1;n<=seed.escape;++n){
                q=orbitStep(q,c,dynamics);
                if(n%step==0 || n==seed.escape)path.points.push_back({q,n});
            }
            reversePaths.push_back(std::move(path));
        }
        changeEpoch();presentation.clear();reverseNormalization={};histogram.resize(5ull*rp.grid->count);
        if(reversePaths.empty()){
            std::fill(pixels.begin(),pixels.end(),0xff000000u);
            uploadImage(texture.get(),*rp.grid,pixels);
            hostPixelsCurrent=true;
        }
        reverseStart=Clock::now();reverseActive=!reversePaths.empty();
    };
    auto drawReverse=[&](double t){
        std::fill(histogram.begin(),histogram.end(),uint64_t(0));
        for(const auto& path:reversePaths){
            const bool square=path.dynamics.dynamics.kernel==DynamicsKernel::Square;
            const auto potential=square?potentialCode(path.seed.logPotential):0u;
            const double position=double(path.seed.escape)*(1.0-t);
            const double window=std::max(2.0,0.22*path.seed.escape);
            for(const auto& point:path.points){
                if(point.n<position || point.n>position+window)continue;
                const uint64_t salt=hash64(uint64_t(point.n-1)^seedSalt(path.seed));
                addVisit(histogram,point.q,path.dynamics,rp,point.n,path.seed.weight,
                         orbitColorCode(potential,point.n,square),salt);
            }
        }
        dirtyTexture=true;
    };

    int lastDrawableW=0,lastDrawableH=0;
    SDL_RendererInfo rendererInfo{};
    SDL_GetRendererInfo(renderer,&rendererInfo);
    auto resizeDrawable=[&](){
        if(paused && presentation.hasShown())return; // Keep the published pixels while frozen.
        int w=0,h=0;
        if(SDL_GetRendererOutputSize(renderer,&w,&h)!=0 || w<=0 || h<=0){
            if(texture)return;
            w=rp.grid->width;h=rp.grid->height;
        }
        if(w==lastDrawableW && h==lastDrawableH)return;
        auto [gw,gh]=opt.display.fit(w,h,rendererInfo.max_texture_width,rendererInfo.max_texture_height);
        // The old request remains self-contained until this entire replacement is ready.
        for(;;){
            const bool resized=gw!=rp.grid->width||gh!=rp.grid->height;
            // A change of output scale alone does not invalidate the cache.
            if(texture&&!resized){lastDrawableW=w;lastDrawableH=h;return;}
            GridPtr next;DisplayTexture nextTexture(nullptr,SDL_DestroyTexture);std::vector<uint32_t> black;
            try{
                next=resized?std::make_shared<const GridSize>(gw,gh):rp.grid;
                nextTexture.reset(SDL_CreateTexture(renderer,SDL_PIXELFORMAT_ARGB8888,SDL_TEXTUREACCESS_STREAMING,gw,gh));
                if(!nextTexture)throw std::runtime_error(SDL_GetError());
#if SDL_VERSION_ATLEAST(2,0,12)
                SDL_SetTextureScaleMode(nextTexture.get(),SDL_ScaleModeLinear);
#endif
                black.assign(next->count,0xff000000u);
                if(uploadImage(nextTexture.get(),*next,black)!=0)throw std::runtime_error(SDL_GetError());
                if(resized)backend->resizeGrid(next);
            }catch(const std::exception& e){
                if(gw<=1 && gh<=1)throw;
                std::cerr<<"Grid "<<gw<<"x"<<gh<<" unavailable: "<<e.what()<<". Trying half resolution.\n";
                gw=std::max(1,gw/2);gh=std::max(1,gh/2);continue;
            }
            rp.grid=std::move(next);texture=std::move(nextTexture);pixels.swap(black);
            deviceDisplay.configure(texture.get(),*rp.grid);hostPixelsCurrent=true;
            lastDrawableW=w;lastDrawableH=h;
            presentation.clear();reversePaths.clear();histogram.clear();reverseSamples.clear();
            if(resized)changeEpoch();
            std::cout<<"Grid "<<gw<<"x"<<gh<<" on "<<w<<"x"<<h<<", target "<<opt.display.hz<<" Hz\n";
            break;
        }
    };

    auto snapshotState=[&](){
        auto state=session.parameters();state.set("session.frozen",paused||freezeWhenReady);
        const auto current=producer.telemetry();
        state.set("cache.epoch",current.epoch).set("cache.seed_cursor",current.seedCursor)
            .set("cache.candidate_count",current.candidates).set("cache.rebuilding",current.rebuilding)
            .set("numerical.backend",backend->name());
        return state;
    };
    auto logGesture=[&](const std::string& event){
        try{
            const auto state=snapshotState();
            replayCapture.record(event,state);journal.record(event,state);
        }
        catch(const std::exception& e){navigationStatus=std::string("HISTORY: ")+e.what();std::cerr<<navigationStatus<<"\n";}
    };
    auto applyChanges=[&](const SessionChange& change,unsigned modifiers)->bool{
        if(change.quit)running=false;
        if(change.replayTakeover&&playback.controlling()){
            playback.takeover();navigationStatus="REPLAY TAKEN OVER; NAVIGATION IS LIVE";
        }
        if(change.replayPause&&playback.controlling())playback.togglePause(navigation_replay::wallMicroseconds());
        if(change.replayRateFactor!=1.&&playback.controlling())
            playback.setRate(std::clamp(playback.rate()*change.replayRateFactor,navigation_replay::minimumRate,navigation_replay::maximumRate),navigation_replay::wallMicroseconds());
        if(change.freeze){freezeWhenReady=false;producer.pause(paused);}
        if(change.view){depthProbeDirty=true;invalidateView();}
        if(change.dynamics)changeEpoch();
        if(change.color){dirtyTexture=true;presentation.invalidateColor();}
        if(change.cancelReverse)reverseActive=false;
        if(change.fullscreen)toggleFullscreen();
        if(change.reverse){beginReverseClear();lastDepthProbe=0;depthProbeDirty=true;}
        if(change.hudPage){auto& panel=(modifiers&KMOD_CTRL)?memHud:navHud;panel.turnPage(modifiers&KMOD_SHIFT);}
        if(change.renderOrderChanged){
            navigationStatus=std::string("ORBIT BLOCKS: ")+orbitRenderOrderName(opt.renderOrder)+"   CTRL+B NEXT / CTRL+SHIFT+B PREVIOUS";
            std::cout<<navigationStatus<<'\n';
        }
        static constexpr const char* twistIdentityNotice="TWIST 0 DEG: WHEEL UP FOR EFFECT; DIRECTION SAVED";
        if(change.twistDirectionInactive){
            // This banner remains visible with H-hidden navigation controls.
            // Refresh its lifetime while steering, without changing strength.
            navigationStatus=twistIdentityNotice;
            navigationStatusChanged=Clock::now();
        }else if(rp.twistAngle>0 && navigationStatus==twistIdentityNotice)navigationStatus.clear();
        if(change.audioProfile>=0)audioService.setProfile(change.audioProfile);
        if(change.audioSlop!=0)audioService.changeSlop(change.audioSlop);
        if(change.audioProfile>=0||change.audioSlop!=0){
            const auto settings=audioService.settings();ui.audioProfile=settings.profileName;ui.audioSlop=settings.slop;
        }
        navHud.visible=ui.navVisible;memHud.visible=ui.memVisible;
        if(change.audioChanged){
            audio.color=ui.audioColor;audio.showSpectrogram=ui.audioSpectrum;
            audio.showNotes=ui.audioNotes;audio.mode=ui.audioMode;
        }
        if(change.screenshot){
            if(!presentation.hasShown()){
                navigationStatus="SCREENSHOT: VIEW IS STILL PREPARING";std::cout<<navigationStatus<<'\n';
            }else try{
                const auto path=saveDisplayedScreenshot();
                navigationStatus="SCREENSHOT: "+path;std::cout<<navigationStatus<<'\n';
            }catch(const std::exception& e){navigationStatus=std::string("SCREENSHOT: ")+e.what();std::cerr<<navigationStatus<<'\n';}
        }
        if(change.toggleReplayRecording){
            replayCapture.toggle(snapshotState());navigationStatus=replayCapture.status();
        }
        if(change.bookmark){
            try{
                const auto state=snapshotState();replayCapture.record("bookmark",state);
                journal.bookmark(state);navigationStatus="BOOKMARK QUEUED";
            }
            catch(const std::exception& e){navigationStatus=std::string("BOOKMARK: ")+e.what();std::cerr<<navigationStatus<<"\n";}
            return true;
        }
        return false;
    };
    auto takeOver=[&](){
        if(!playback.controlling())return;
        playback.takeover();navigationStatus="REPLAY TAKEN OVER; NAVIGATION IS LIVE";
        logGesture("replay-takeover");
    };
    auto applyReplayState=[&](const navigation_io::Entry& entry){
        // Validate and allocate temporary state before committing any parameter.
        navigation_replay::State next(entry.snapshot(),opt);
        const bool dynamics=navigation_replay::dynamicsChanged(session,next);
        const bool view=navigation_replay::viewChanged(session,next);
        const bool requestedFreeze=next.ui.frozen;
        const bool profileChanged=ui.audioProfile!=next.ui.audioProfile;
        const bool slopChanged=ui.audioSlop!=next.ui.audioSlop;
        const bool audioChanged=ui.audioColor!=next.ui.audioColor||ui.audioSpectrum!=next.ui.audioSpectrum||
            ui.audioNotes!=next.ui.audioNotes||ui.audioMode!=next.ui.audioMode;
        next.camera.grid=rp.grid; // local drawable size is a rendering condition
        next.ui.page=ui.page;next.ui.navVisible=ui.navVisible;next.ui.memVisible=ui.memVisible;
        next.ui.frozen=paused;
        session.options=std::move(next.options);session.geometry=next.geometry;
        session.frame=next.frame;session.camera=next.camera;session.drawing=next.drawing;session.ui=next.ui;
        SessionChange change;change.dynamics=dynamics;change.view=view;change.color=true;change.audioChanged=audioChanged;
        applyChanges(change,0);
        const auto population=producer.telemetry();
        if(navigation_replay::needsPopulationWarmup(requestedFreeze,population,opt.noGenerate)){
            freezeWhenReady=true;paused=false;producer.pause(false);
        }else{
            freezeWhenReady=false;paused=opt.noGenerate||requestedFreeze;producer.pause(paused);
        }
        if(profileChanged)audioService.setProfile(ui.audioProfile);
        if(slopChanged)audioService.setSlop(ui.audioSlop);
        logGesture("replay-state:"+std::to_string(entry.sequence));
    };
    InputRouter input(controller,session,window,renderer,*cursor,menuHits,applyChanges,logGesture,
        [&](){return playback.controlling();},takeOver);
    resizeDrawable(); // The first gesture and recording state use the local render grid.
    const std::string startEvent=clip?"replay-start":restored?"restore":"start";
    logGesture(startEvent);
    replayCapture.start(opt.sessionReplay,snapshotState(),startEvent);
    std::string previousRecordingStatus;

    while(running){
        const auto frameStart=Clock::now();editedThisFrame=false;
        input.pump();
        if(!running) break;
        playback.tick(navigation_replay::wallMicroseconds(),controlsScreen!=0 || !presentation.hasShown());
        const auto replayWork=Clock::now();
        for(unsigned applied=0;applied<16&&milliseconds(replayWork)<4.;++applied){
            const auto* entry=playback.due();if(!entry)break;
            try{applyReplayState(*entry);playback.consume();}
            catch(const std::exception& e){
                playback.takeover();ui.animate=false;
                navigationStatus=std::string("REPLAY STOPPED: ")+e.what();std::cerr<<navigationStatus<<'\n';break;
            }
        }
        replayCapture.poll();
        const auto& recordingStatus=replayCapture.status();
        if(recordingStatus!=previousRecordingStatus){previousRecordingStatus=recordingStatus;if(!recordingStatus.empty())navigationStatus=recordingStatus;}
        resizeDrawable();
        if(controlsScreen){
            pipeline.commit(session,false);pipeline.refresh();
            const auto error=journal.lastError();if(!error.empty())navigationStatus=error;
            if(!replayCapture.error().empty())navigationStatus="REPLAY: "+replayCapture.error();
            drawControlPages(renderer,controlsScreen,frame,rp,draw,paused,menuHits,navigationStatus,colorKnob,&playback,opt.renderOrder,replayCapture.manualActive());
            if(!opt.uiScreenshot.empty()){
                int w=0,h=0;SDL_GetRendererOutputSize(renderer,&w,&h);
                std::vector<uint32_t> capture(size_t(w)*h);
                if(SDL_RenderReadPixels(renderer,nullptr,SDL_PIXELFORMAT_ARGB8888,capture.data(),w*4)!=0)throw std::runtime_error(SDL_GetError());
                SDL_Surface* surface=SDL_CreateRGBSurfaceWithFormatFrom(capture.data(),w,h,32,w*4,SDL_PIXELFORMAT_ARGB8888);
                if(!surface||SDL_SaveBMP(surface,opt.uiScreenshot.c_str())!=0)throw std::runtime_error(SDL_GetError());
                SDL_FreeSurface(surface);running=false;continue;
            }
            present(frameStart);priorTick=Clock::now();
            std::this_thread::sleep_until(opt.display.deadline(frameStart));continue;
        }
        auto now=Clock::now();double interval=std::chrono::duration<double>(now-priorTick).count();
        if(interval>.001)displayFPS=displayFPS?(.85*displayFPS+.15/interval):1./interval;
        double dt=std::min(.1,interval);priorTick=now;
        const unsigned mods=SDL_GetModState();
        const auto flight=input.flight();
        if(flight.moving()&&!playback.controlling()){
            applyChanges(controller.fly(flight,dt,mods),mods);logGesture("flight");
        }
        if(!playback.controlling()&&controller.alignNavigation(dt,input.dragging()||flight.held))logGesture("alignment");
        // Audio capture + DFT happen on an independent thread. The SDL
        // display thread only consumes the latest completed analysis.
        if(audio.enabled){
            const auto newest=audioService.latest();
            hudAudio=newest;
            if(newest.sequence != lastAudioSequence){
                lastAudioSequence=newest.sequence;
                if(newest.historySequence!=lastAudioHistorySequence){
                    lastAudioHistorySequence=newest.historySequence;
                    audio.push(newest.bands,newest.notes);
                    if(audio.showSpectrogram && specTexture){
                        makeSpectrogram(audio,spectrogram);
                        SDL_UpdateTexture(specTexture.get(),nullptr,spectrogram.data(),AUDIO_COLUMNS*4);
                    }
                }else{
                    // Faster octave updates affect color immediately without
                    // changing the spectrogram's uniform 20 Hz time axis.
                    audio.setLevels(newest.bands,newest.notes);
                }
                if(audio.color || octavePotential)dirtyTexture=true;
            }
        }
        if(!playback.controlling()&&animate && snap.size()>=128 && (depthProbeDirty||snap.size()>=lastDepthProbe+8192)){
            std::vector<Seed> sample(std::min(4096u,snap.blocks.back().count));
            DepthSpan span;
            if(snap.blocks.back().inspect(*backend,0,unsigned(sample.size()),sample.data()) &&
               occupiedDepth(sample,frame,rp,span))depthSpan=span;
            lastDepthProbe=snap.size();depthProbeDirty=false;
        }
        if(!playback.controlling()){
            const auto motion=controller.animate(dt,depthSpan);applyChanges(motion,mods);
            if(motion.view)logGesture("sweep");
        }
        const auto committed=pipeline.commit(session,!presentation.collecting()||!editedThisFrame||opt.responsiveness>=1.);
        if(committed.changed)binsChanged=true;
        pipeline.refresh();
        if(freezeWhenReady&&snap.size()){
            producer.pause(true);paused=true;if(!playback.controlling())animate=false;freezeWhenReady=false;pipeline.refresh();logGesture("restore-freeze");
        }
        const auto historyError=journal.lastError();if(!historyError.empty())navigationStatus=historyError;
        const auto& recordingError=replayCapture.error();if(!recordingError.empty())navigationStatus="REPLAY: "+recordingError;
        const bool preview=milliseconds(lastCameraMove)<150 || input.recentlyReleased() || input.dragging() || (!playback.controlling()&&animate);
        size_t replayPending=0;
        if(reverseActive){
            replayPending=projection.pending(snap);
            double t=milliseconds(reverseStart)/(1000.*ReverseSeconds);
            if(t>=1){reverseActive=false;reversePaths.clear();dirtyTexture=true;}
            else{
                drawReverse(t);
                colorizeStructural(*rp.grid,histogram,pixels,draw,audio,reverseSamples,reverseNormalization,true,true);
                presentation.direct(FrameContrast::measure(*rp.grid,pixels,reverseNormalization.contributingPixels()));
                modulateAudio(pixels,audio);uploadImage(texture.get(),*rp.grid,pixels);
                hostPixelsCurrent=true;
            }
        }
        if(!reverseActive){
            presentation.begin(snap.view);
            if(pipeline.renderOrbits(preview?ProjectionMode::Preview:ProjectionMode::Refine,opt.renderOrder))binsChanged=true;
            replayPending=projection.pending(snap);
            // A sparse or empty target can finish after a real search in this
            // view and sufficient replay. Paused views can exhaust a finite cache.
            const bool exhausted=paused && !snap.rebuilding && replayPending==0;
            // Re-evaluated history is a real search even when generation is
            // paused. An empty frozen view need not drain the entire archive
            // before it can replace the previous image.
            const bool searched=exhausted || projection.binned>=131072 ||
                (snap.viewTrials>=131072 && (replayPending==0 || projection.binned>=65536));
            const bool startupExpired=presentation.startupExpired();
            const bool statisticsChanged=!sameColorStatistics(measuredDraw,draw);
            if(statisticsChanged)presentation.invalidateColor();
            const bool refreshStats=binsChanged || ((searched || startupExpired) && !presentation.hasShown()) || statisticsChanged;
            bool recolored=false;
            if(refreshStats || dirtyTexture || backend->normalization.adjusting()){
                const bool allowSparse=presentation.hasShown() || searched || startupExpired || opt.responsiveness>=1.;
                recolored=deviceDisplay.active()
                    ?backend->colorDevice(deviceContrast,draw,audio,refreshStats,allowSparse)
                    :backend->color(presentation.candidate,draw,audio,refreshStats,allowSparse);
                measuredDraw=draw;binsChanged=false;dirtyTexture=false;
            }
            if(deviceDisplay.active()){
                if(presentation.advanceMeasured(*replayCamera.grid,recolored,deviceContrast,
                        projection.binned,searched,exhausted,opt.responsiveness)){
                    deviceDisplay.publish(audio);hostPixelsCurrent=false;
                }
            }else if(presentation.advance(pixels,*replayCamera.grid,recolored,backend->normalization.contributingPixels(),
                                    projection.binned,searched,exhausted,opt.responsiveness)){
                modulateAudio(pixels,audio);
                uploadImage(texture.get(),*rp.grid,pixels);
                hostPixelsCurrent=true;
            }
        }
        const auto done=Clock::now();
        if(lastEpoch!=snap.epoch){
            lastEpoch=snap.epoch;lastTrials=lastAccepted=0;lastPrint=done;
            trialsPerSecond=admittedPerSecond=0;
        }
        if(milliseconds(lastPrint)>=1000){
            const double seconds=milliseconds(lastPrint)/1000.;
            trialsPerSecond=(snap.trials-lastTrials)/seconds;admittedPerSecond=(snap.accepted-lastAccepted)/seconds;
            lastTrials=snap.trials;lastAccepted=snap.accepted;lastPrint=done;
            std::cout<<"trials/s="<<uint64_t(trialsPerSecond)<<" candidates/s="<<uint64_t(admittedPerSecond)
                     <<" cached="<<snap.size()<<" binned="<<projection.binned<<" blocks="<<snap.blocks.size()<<" evicted="<<snap.evicted
                     <<" epoch="<<snap.epoch<<"\n";
            if(opt.transferStats){
                for(const auto& report:{backend->transferReport(),imageUploads.report("SDL_IMAGE_UPLOAD"),
                        deviceDisplay.transferReport(),recorder?recorder->transferReport():std::string{}})
                    if(!report.empty())std::cout<<report<<'\n';
            }
        }
        SDL_SetRenderDrawColor(renderer,0,0,0,255);SDL_RenderClear(renderer);
        SDL_Rect image=displayRect(renderer);
        const auto area=DisplaySettings::imageArea(image.w,image.h,*rp.grid);
        const SDL_Rect destination{area.x,area.y,area.w,area.h};
        SDL_RenderCopy(renderer,texture.get(),nullptr,&destination);
        const bool showSpectrum=(navHud.visible || memHud.visible) && audio.enabled && audio.showSpectrogram && specTexture;
        if(showSpectrum){
            SDL_Rect sr{image.x,image.y+image.h-image.h/5,image.w,image.h/5};SDL_RenderCopy(renderer,specTexture.get(),nullptr,&sr);
        }
        auto fmt=[](double v,int digits){std::ostringstream s;s<<std::fixed<<std::setprecision(digits)<<v;return s.str();};
        std::string mode=reverseActive?"REVERSE":!presentation.hasShown()?"PREPARING":paused?"FROZEN":preview?"PREVIEW":
                         replayPending?"REFINING":"SAMPLING";
        const int side=std::min(image.w,image.h);
        const float navScale=std::max(side>=360?2:1,int(std::lround(side/470.)));
        const float memScale=std::min(navScale,std::max(1.5f,.82f*navScale));
        const int gap=std::max(2,int(navScale*2));
        if(!presentation.hasShown()){
            const int size=std::max(1,int(navScale));
            const double progress=presentation.startupProgress(*replayCamera.grid,projection.binned);
            const std::string label="PREPARING VIEW  "+std::to_string(int(100*progress))+"%";
            const int width=std::min(std::max(1,image.w-24),std::max(180,24*6*size));
            const int x=image.x+(image.w-width)/2,y=image.y+image.h/2;
            SDL_SetRenderDrawColor(renderer,190,200,215,255);
            drawText(renderer,image.x+std::max(0,(image.w-int(label.size())*6*size)/2),y-13*size,label,size);
            SDL_Rect track{x,y,width,std::max(3,2*size)};
            SDL_SetRenderDrawColor(renderer,30,38,50,255);SDL_RenderFillRect(renderer,&track);
            track.w=int(width*progress);
            SDL_SetRenderDrawColor(renderer,120,155,190,255);SDL_RenderFillRect(renderer,&track);
        }
        SDL_Rect room{image.x+gap,image.y+gap,std::max(0,image.w-2*gap),std::max(0,image.h-2*gap)};
        if(showSpectrum)room.h=std::max(0,room.h-image.h/5);
        auto on=[](bool v)->std::string{return v?"ON":"OFF";};
        if(navHud.visible){
            const std::string instruction=rp.twistMode?"RIGHT XY  MIDDLE HORIZONTAL  WHEEL STRENGTH":"LEFT PAN  RIGHT TURN  MIDDLE ROLL  WHEEL ZOOM";
            const std::vector<std::vector<std::string>> sections={{
                rp.twistMode?"EDIT TWIST  1 STRENGTH + 3 DIRECTION ROTATIONS":
                    "EDIT VIEW  "+std::string(navigationBankName(rp.bank))+"  "+navigationSlotLabel(rp,mods),
                instruction,
                "WASD MOVE  Q/E DOWN/UP  SHIFT FINE  R VIEW/TWIST  CTRL+D SAVE  TAB HELP",
                "ZOOM "+fmt(3./rp.view.span,2)+"  TWIST "+fmt(rp.twistAngle*180/PI,1)+" DEG"+
                    (rp.twistAngle==0?" IDENTITY  ":" ACTIVE  ")+(snap.rebuilding?"RECLASSIFYING":mode)+
                    "  "+dynamicsKernelName(frame.dynamics)+" "+std::to_string(frame.dynamics.dimension)+"D"
            }};
            SDL_Rect top=room;top.h=std::min(std::max(1,room.h/3),int((4*9+4)*navScale));
            const auto strip=navHud.draw(renderer,top,navScale,sections);room.y+=strip.h+gap;room.h=std::max(0,room.h-strip.h-gap);
        }
        if(memHud.visible){
            static const char* potential[]={"MONO","PALETTE","RELIEF","SPREAD","RELIEF+SPREAD"};
            static const char* audioModes[]={"OCTAVE RGB","PITCH HUE","PITCH SATURATION","OCTAVE HUE",
                "NOTE BRIGHTNESS","CHROMA TINT","NOTE HUE / OCTAVE SAT","OCTAVE HUE / NOTE SAT"};
            const auto block=producer.blockLength();
            const auto diskBlocks=snap.blocks.size()-snap.hotBlocks;
            uint64_t cachedSeeds=0,diskSeeds=0;
            for(const auto& b:snap.blocks){cachedSeeds+=b.count;if(b.archive)diskSeeds+=b.count;}
            auto mib=[&](uint64_t seeds){return fmt(double(seeds)*sizeof(Seed)/(1024.*1024.),0);};
            auto millions=[](uint64_t count){
                constexpr uint64_t million=1000000;
                if(!count)return std::string("0M");
                if(count<million)return std::string("<1M");
                return std::to_string(count/million+(count%million>=million/2))+"M";
            };
            const std::vector<std::vector<std::string>> sections={
                {"MEM "+mib(uint64_t(snap.hotBlocks)*block)+" MIB","DISK "+mib(diskSeeds)+" MIB",
                 "CACHED "+millions(cachedSeeds),"BINNED "+millions(projection.binned),
                 "PENDING "+millions(replayPending),"FPS "+std::to_string(std::lround(displayFPS)),std::string("CTRL+B ")+orbitRenderOrderName(opt.renderOrder)},
                {"[CACHE DETAILS]","STATE "+mode,"EPOCH "+std::to_string(snap.epoch),
                 "MEM BLOCKS "+std::to_string(snap.hotBlocks),"DISK BLOCKS "+std::to_string(diskBlocks),
                 "SEEDS/BLOCK "+std::to_string(block),"MEM CAP "+mib(producer.capacity())+" MIB",
                 "MEM LIMIT "+std::to_string(opt.cacheMB)+" MIB","DISK LIMIT "+std::to_string(opt.diskCacheMB)+" MIB",
                 "GEN LIMIT "+(opt.generationMBs?std::to_string(opt.generationMBs)+" MIB/S":std::string("UNPACED")),
                 "EVICTED BLOCKS "+std::to_string(snap.evicted),
                 "TRIALS/S "+millions(uint64_t(trialsPerSecond)),"CANDIDATES/S "+millions(uint64_t(admittedPerSecond)),
                 "GENERATION "+on(!paused && !opt.noGenerate),"CACHE DIR "+(opt.diskCacheMB?opt.cacheDir:std::string("OFF"))},
                {"[DISPLAY]",std::string("BACKEND ")+backend->name(),std::string("TRANSFER ")+deviceDisplay.name(),"GRID "+std::to_string(rp.grid->width)+" X "+std::to_string(rp.grid->height),
                 "HOLD "+std::to_string(presentation.heldFrames())+"/5","FULLSCREEN "+on(isFullscreen()),"RECORD "+on(recorder && recorder->recording()),
                 std::string("T ")+measureName(draw,frame.dynamics),std::string("Y ")+paletteName(draw),
                 std::string("U ")+colorAxisName(draw,frame.dynamics),std::string(colorKnob==0?"[HUE] ":"HUE ")+std::to_string(draw.hue),
                 std::string(colorKnob==1?"[CONTRAST] ":"CONTRAST ")+std::to_string(draw.contrast),
                 std::string(colorKnob==2?"[TIME] ":"TIME ")+std::to_string(draw.time),
                 std::string("P ")+potential[potentialMode],"EXPOSURE "+fmt(draw.exposure,4),"OCTAVE GATE "+on(octavePotential)},
                {"[AUDIO]","MIC "+on(audio.enabled),"COLOR "+on(audio.color),std::string("MODE ")+audioModes[audio.mode],
                 std::string("PROFILE ")+ui.audioProfile,"SOFTNESS "+fmt(ui.audioSlop,3),"SPECTRUM "+on(audio.showSpectrogram),
                 "NOTES "+on(audio.showNotes),"DSP "+fmt(hudAudio.dspMs,1)+" MS","QUEUE "+fmt(hudAudio.queueMs,0)+" MS",
                 "DROPS "+std::to_string(hudAudio.overflows)},
                {"[RUN OPTIONS]","MAX ITER "+std::to_string(opt.maxIter),
                 std::string("PROPOSAL ")+(opt.domain==SampleDomain::Image?"IMAGE":
                     opt.domain==defaultDomain || !opt.adaptive || classicDynamics(frame)?"UNIFORM":"ADAPTIVE"),
                 "ADAPTIVE REQUEST "+on(opt.adaptive),"RECORD REQUEST "+on(opt.record),
                 std::string("BACKEND REQUEST ")+(opt.cpu?"CPU":opt.cuda?"CUDA":opt.opencl?"OPENCL":"AUTO"),
                 "GPU FILTER "+opt.vendor,std::string("CPU MATH FP32")},
                {"[BENCHMARK ONLY]","SEEDS "+std::to_string(opt.seeds),"ACTIVE "+std::to_string(opt.active),"FRAMES "+std::to_string(opt.frames)}
            };
            room.w=std::min(room.w,std::max(152,image.w/2));
            memHud.draw(renderer,room,memScale,sections);
        }
        menuHits.clear();
        if(navHud.visible){
            // Keep the live controls above the recording/replay/status rows.
            // Reserving the two normal rows also avoids shifting a held slider
            // when a transient status message appears or disappears.
            const int bannerHeight=9*std::max(1,int(navScale))+8;
            const int rows=replayCapture.manualActive()?3:2;
            SDL_Rect controlsImage=image;
            controlsImage.h=std::max(0,image.h-std::max(rows*(bannerHeight+4),showSpectrum?image.h/5:0));
            drawTwistOverlay(renderer,frame,rp,controlsImage,menuHits);
        }
        if(playback.controlling()){
            const int size=std::max(1,int(navScale)),height=9*size+8;
            SDL_Rect banner{image.x+4,image.y+image.h-2*height-8,std::max(0,image.w-8),height};
            SDL_SetRenderDrawColor(renderer,16,32,48,255);SDL_RenderFillRect(renderer,&banner);
            auto label=playback.status(!presentation.hasShown())+"   CTRL+SPACE PAUSE   CTRL+-/= RATE";
            const auto count=size_t(std::max(0,(banner.w-8)/(6*size)));
            drawText(renderer,banner.x+4,banner.y+4,label.substr(0,count),size);
        }
        if(replayCapture.manualActive()){
            const int size=std::max(1,int(navScale)),height=9*size+8;
            SDL_Rect badge{image.x+4,image.y+image.h-3*height-12,std::max(0,std::min(image.w-8,36*6*size)),height};
            SDL_SetRenderDrawColor(renderer,112,24,36,255);SDL_RenderFillRect(renderer,&badge);
            const auto count=size_t(std::max(0,(badge.w-8)/(6*size)));
            drawText(renderer,badge.x+4,badge.y+4,std::string("REPLAY REC   CTRL+SHIFT+D STOP").substr(0,count),size);
        }
        if(navigationStatus!=shownNavigationStatus){shownNavigationStatus=navigationStatus;navigationStatusChanged=Clock::now();}
        if(!navigationStatus.empty()&&(!historyError.empty()||!recordingError.empty()||milliseconds(navigationStatusChanged)<4000)){
            const int size=std::max(1,int(navScale)),height=9*size+8;
            SDL_Rect banner{image.x+4,image.y+image.h-height-4,std::max(0,image.w-8),height};
            SDL_SetRenderDrawColor(renderer,16,25,40,255);SDL_RenderFillRect(renderer,&banner);
            const auto count=size_t(std::max(0,(banner.w-8)/(6*size)));
            drawText(renderer,banner.x+4,banner.y+4,navigationStatus.substr(0,count),size);
        }
        present(frameStart);pipeline.presented();
        std::this_thread::sleep_until(opt.display.deadline(frameStart));
    }
    logGesture("exit");replayCapture.finish(snapshotState());journal.flush();
    if(!journal.lastError().empty())std::cerr<<journal.lastError()<<"\n";
    audioService.stop();
    return 0;
}

#endif // SEDONIBRUHT_NO_SDL
static void flightControlsSelfTest(){
    auto require=[](bool ok,const char* why){if(!ok)throw std::runtime_error(std::string("Flight controls: ")+why);};
    auto close=[](const Sedenion& a,const Sedenion& b){const auto d=a-b;return dot(d,d)<1.e-22;};
    Options opt;opt.cpu=true;opt.record=false;opt.preset=5;
    ExplorerSession base(opt,std::nullopt);
    rotateCamera(base.frame,base.camera,0,7,.43);rotateCamera(base.frame,base.camera,1,10,-.31);
    const unsigned modifiers[]={0u,unsigned(KMOD_CTRL),unsigned(KMOD_ALT),unsigned(KMOD_CTRL|KMOD_ALT)};
    for(bool twist:{false,true})for(int bank=0;bank<4;++bank)for(unsigned mod:modifiers){
        auto s=base;s.camera.twistMode=twist;s.camera.bank=bank;s.ui.animate=true;
        const auto before=cameraPosition(s.frame,s.camera),q0=s.frame.q0,u=s.frame.u;
        const auto right=s.frame.axes[0],up=s.frame.axes[1]*-1.;
        const auto forward=navigationDirection(s.camera,2*modifierSlot(mod));
        SessionController c(s);const auto change=c.fly({1,-1,1,true},.04,mod);
        const double step=.04*s.camera.view.span*.7/std::sqrt(3.);
        require(close(cameraPosition(s.frame,s.camera)-before,(forward-right+up)*step),"rotated local motion or modifier bank");
        require(change.view&&!change.dynamics&&!s.ui.animate,"flight must update view only and stop sweeping");
        require(close(q0,s.frame.q0)&&close(u,s.frame.u),"flight edited q0 or u");
        require(close(right,s.frame.axes[0])&&close(up,s.frame.axes[1]*-1.),"translation rotated the camera");
    }
    auto displacement=[&](FlightIntent input,double dt,unsigned mod){
        auto s=base;const auto before=cameraPosition(s.frame,s.camera);SessionController c(s);
        c.fly(input,dt,mod);return cameraPosition(s.frame,s.camera)-before;
    };
    const auto straight=displacement({1,0,0,true},.04,0);
    const auto diagonal=displacement({1,1,1,true},.04,0);
    require(std::abs(dot(straight,straight)-dot(diagonal,diagonal))<1.e-12,"diagonal speed boost");
    require(close(displacement({1,0,0,true},.04,KMOD_SHIFT)*fineDivisor,straight),"fine-flight scale");
    require(close(displacement({1,0,0,true},1.,0),displacement({1,0,0,true},.1,0)),"long-frame movement cap");
    require(close(displacement({0,0,1,true},.04,0),base.frame.axes[1]*(-.04*base.camera.view.span*.7)),"up/down orientation");
    require(close(displacement({0,0,0,true},.04,0),Sedenion{})&&close(displacement({1,0,0,true},0,0),Sedenion{}),"idle movement");
#ifndef SEDONIBRUHT_NO_SDL
    using A=ExplorerAction;
    for(int page:{0,1,2}){
        for(SDL_Keycode key:{SDLK_w,SDLK_s,SDLK_a,SDLK_d,SDLK_q,SDLK_e})
            require(keyboardCommand(key,0,page).action==A::None,"plain flight key dispatched a setting");
        require(keyboardCommand(SDLK_d,KMOD_CTRL,page,true).action==A::Bookmark,"bookmark binding");
        require(keyboardCommand(SDLK_d,KMOD_CTRL|KMOD_SHIFT,page,true).action==A::RecordReplay,"replay recording binding");
        require(keyboardCommand(SDLK_s,KMOD_CTRL,page,true).action==A::Screenshot&&keyboardCommand(SDLK_F12,0,page,true).action==A::Screenshot,"screenshot bindings");
        require(keyboardCommand(SDLK_b,KMOD_CTRL,page,true).action==A::RenderOrder&&keyboardCommand(SDLK_b,0,page).action==A::AudioNotes,"block priority binding");
        require(keyboardCommand(SDLK_t,KMOD_CTRL,page).action==A::Measure&&keyboardCommand(SDLK_y,KMOD_CTRL,page).action==A::Palette,
            "custom measure/palette bindings");
        require(keyboardCommand(SDLK_u,KMOD_CTRL,page).action==A::ColorAxis&&keyboardCommand(SDLK_u,0,page).action==A::ColorAxis,
            "custom/preset color-axis bindings");
        require(keyboardCommand(SDLK_r,0,page).action==A::TwistMode&&keyboardCommand(SDLK_r,KMOD_SHIFT,page).action==A::TwistMode,"Twist mode binding");
        require(keyboardCommand(SDLK_r,KMOD_CTRL,page).action==A::Reverse&&keyboardCommand(SDLK_r,KMOD_ALT,page).action==A::None,"modified R bindings");
        require(keyboardCommand(SDLK_u,KMOD_CTRL|KMOD_ALT,page).action==A::ColorAxis,"retired Twist chord changed U color-axis routing");
        require(keyboardCommand(SDLK_g,0,page).action==A::AudioSpectrum&&keyboardCommand(SDLK_g,KMOD_CTRL,page).action==A::AudioColor,"audio bindings");
        const auto projection=keyboardCommand(SDLK_p,KMOD_CTRL,page);
        require(projection.action==A::DepthMode&&projection.argument==2&&keyboardCommand(SDLK_p,0,page).action==A::Potential,"projection/shading bindings");
        for(SDL_Keycode key:{SDLK_9,SDLK_0}){
            const auto real=keyboardCommand(key,0,page),imag=keyboardCommand(key,KMOD_ALT,page);
            require(real.action==A::Q0Real&&imag.action==A::Q0Imaginary&&real.amount==imag.amount&&real.amount==(key==SDLK_9?-1.:1.),"q0 bindings");
        }
    }
    for(int scan:{SDL_SCANCODE_D,SDL_SCANCODE_S})for(unsigned chord:{unsigned(KMOD_CTRL),unsigned(KMOD_CTRL|KMOD_SHIFT),unsigned(KMOD_CTRL|KMOD_ALT)})for(bool modifiersFirst:{false,true}){
        FlightKeyboard k;std::array<Uint8,512> keys{};keys[scan]=1;k.key(scan,true,chord,false);
        require(!k.read(keys.data(),chord,false).moving()&&!k.canTakeOver(scan,chord,false),"save chord moved or took over replay");
        if(modifiersFirst){
            require(!k.read(keys.data(),0,false).moving()&&!k.canTakeOver(scan,0,false),"releasing Ctrl turned save into flight");
        }
        keys[scan]=0;k.key(scan,false,modifiersFirst?0:chord,false);
        require(!k.read(keys.data(),0,false).moving(),"key-up movement");
        keys[scan]=1;k.key(scan,true,0,false);
        const auto intent=k.read(keys.data(),0,false);
        require((scan==SDL_SCANCODE_D?intent.right==1:intent.forward==-1)&&k.canTakeOver(scan,0,false),"fresh flight key did not resume movement/replay takeover");
    }
    FlightKeyboard k;std::array<Uint8,512> keys{};
    for(int scan:{SDL_SCANCODE_W,SDL_SCANCODE_S,SDL_SCANCODE_A,SDL_SCANCODE_D,SDL_SCANCODE_Q,SDL_SCANCODE_E}){
        keys[scan]=1;k.key(scan,true,0,false);require(k.canTakeOver(scan,0,false)&&FlightKeyboard::symbol(scan)!=0,"physical flight-key takeover");
    }
    const auto opposing=k.read(keys.data(),0,false);
    require(!opposing.moving()&&opposing.held,"opposing keys must cancel but hold navigation alignment");
    keys.fill(0);keys[SDL_SCANCODE_W]=1;k.blockHeld(keys.data());
    require(!k.read(keys.data(),0,true).moving()&&!k.canTakeOver(SDL_SCANCODE_W,0,true),"menu flight or replay takeover");
    require(!k.read(keys.data(),0,false).moving(),"closing menu resumed a held key");
    k.key(SDL_SCANCODE_W,false,0,false);k.key(SDL_SCANCODE_W,true,0,true);
    require(!k.read(keys.data(),0,false).moving(),"menu key leaked into flight");
    k.key(SDL_SCANCODE_W,false,0,false);k.key(SDL_SCANCODE_W,true,0,false);
    require(k.read(keys.data(),0,false).forward==1,"fresh post-menu movement");
    k.focus(false);require(!k.read(keys.data(),0,false).held&&!k.canTakeOver(SDL_SCANCODE_W,0,false),"unfocused flight");
    k.focus(true);require(!k.read(keys.data(),0,false).moving(),"focus gain resumed a stale key");
    k.key(SDL_SCANCODE_W,false,0,false);k.key(SDL_SCANCODE_W,true,0,false);
    require(k.read(keys.data(),0,false).forward==1&&k.canTakeOver(SDL_SCANCODE_W,0,false),"fresh post-focus movement");
    require(!FlightKeyboard::movementKey(500,0)&&FlightKeyboard::symbol(500)==0,"non-flight scancode");
#endif
#ifndef SEDONIBRUHT_NO_SDL
    std::cout<<"Flight controls: local axes, banks, diagonals, fine input, command chords, replay takeover, menu/focus gating: PASS\n";
#else
    std::cout<<"Flight geometry: local axes, banks, diagonals, fine input and movement cap: PASS (SDL key routing omitted)\n";
#endif
}

int main(int argc,char** argv){
try{
    Options configuration=parseOptions(argc,argv);
    if(configuration.selfTest){
#ifndef USE_CUDA
        if(configuration.cuda)throw std::runtime_error("--self-test --cuda requires a CUDA build");
#endif
        displaySettingsSelfTest();navigationSelfTest();stateRoundTripSelfTest();flightControlsSelfTest();startupPresentationSelfTest();cpu_scout::selfTest();
#ifdef USE_CUDA
        if(configuration.cuda){cuda_impl::retainedReplaySelfTest();cuda_impl::presentationSelfTest();}
#endif
        std::cout<<"Integrated navigation/state/scout checks passed. SDL input checks run in SDL builds; CUDA execution requires a CUDA build and device.\n";
        return 0;
    }
#ifdef SEDONIBRUHT_NO_SDL
    if(configuration.scoutDir.empty()&&!configuration.headless)
        throw std::runtime_error("This build has no window services. Use --scout DIR, --headless or --self-test.");
#endif
    std::optional<navigation_io::Snapshot> restored;
    std::optional<navigation_replay::Clip> replay;
    if(!configuration.replayPath.empty()){
        navigation_replay::protectSource(configuration);
        replay=navigation_replay::load(configuration.replayPath);
        navigation_replay::validate(*replay,configuration);
        restored=replay->front().snapshot();
        navigation_replay::restoreOptions(*restored,configuration);
        restored->set("grid.width",initialGrid()->width).set("grid.height",initialGrid()->height)
            .set("session.page",configuration.uiPage);
        std::cout<<"Replay: "<<replay->size()<<" exact parameter states, "
            <<double(replay->durationUs())/1.e6<<" seconds, "<<configuration.replayRate<<"x\n";
        if(replay->stream&&!replay->stream->sealed())
            std::cout<<"Replay recovered through the last complete checksummed state; its final recording seal is absent.\n";
        if(replay->collapsedSessions||replay->backwardClocks)
            std::cout<<"Legacy replay timing: collapsed "<<replay->collapsedSessions<<" session gaps and "
                <<replay->backwardClocks<<" backwards clock jumps; within-session holds retained.\n";
        std::cout<<"Orbit density is regenerated under local rendering conditions; navigation states are replayed in order.\n";
    }
    if(!configuration.restorePath.empty()){
        restored=configuration.restoreIndex<0?navigation_io::Journal::loadLatest(configuration.restorePath):navigation_io::Journal::loadBookmark(configuration.restorePath,configuration.restoreIndex);
        restoreOptions(*restored,configuration);
    }
    if(!configuration.seedImage.empty()){
        configuration.imageFields=image_seed::load(configuration.seedImage,configuration.depthMap,configuration.depthModel,configuration.invertDepth,
            configuration.explicitDepthMix && configuration.image.depthMix>0,configuration.useSobel,configuration.entropyWindow,configuration.splitThreshold);
        if(!configuration.imageFields->hasDepth)configuration.image.depthMix=0;
    }
    prepareStorage(configuration);
    const auto started=Clock::now();
    ExplorerSession session(std::move(configuration),restored);
    if(!session.options.scoutDir.empty())return cpu_scout::run(session);
    // A saved grid may be much larger than the local output. Use a bounded
    // startup grid until SDL can report actual drawable and texture limits.
    if(!session.options.headless)session.camera.grid=initialGrid();
    OrbitPipeline pipeline(session);
    const auto& options=session.options;
    std::cout<<"Sedonibruht "<<BRUHT_VERSION<<" | "<<pipeline.backend().name()
             <<" | "<<pipeline.producer().blockLength()<<" candidates/block | memory capacity "
             <<pipeline.producer().capacity()<<" candidates | disk limit "<<options.diskCacheMB<<" MiB\n";
    if(restored)std::cout<<"Restored parameters; generating a fresh candidate population.\n";
    if(options.headless)return runBenchmark(session,pipeline,started);
#ifndef SEDONIBRUHT_NO_SDL
    return runInteractive(session,pipeline,bool(restored),replay?&*replay:nullptr);
#else
    return 0; // Non-headless, non-scout execution was rejected above.
#endif
}catch(const std::exception& e){std::cerr<<"Sedonibruht: "<<e.what()<<"\n";return 1;}
}
