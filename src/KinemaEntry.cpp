#include "KinemaPlugins.h"

extern "C" {

__attribute__((visibility("default")))
int OfxGetNumberOfPlugins(void) {
    return 5;
}

__attribute__((visibility("default")))
OfxPlugin* OfxGetPlugin(int nth) {
    switch (nth) {
        case 0: return kinema::getMaskDepthPlugin();
        case 1: return kinema::getLensDofPlugin();
        case 2: return kinema::getSubjectAccentPlugin();
        case 3: return kinema::getRelight3DPlugin();
        case 4: return kinema::getCinematicHazePlugin();
        default: return nullptr;
    }
}

} // extern "C"
