#ifndef INC_HOTFISH_BUFFERS_HPP
#define INC_HOTFISH_BUFFERS_HPP

#include <hotfish/hotfish.hpp>

namespace hotfish {

class TripleBuffer {
   public:
    struct Region {
        size_t offset;
        Semaphore* semaphore;
        uint64_t value;
    };

    TripleBuffer(ResourceGroup* rg, size_t size) {
        buffer = rg->allocateBuffer(3 * size);
        pageSize = size;
        for (int i = 0; i < 3; ++i) {
            regions.push_back(Region{
                .offset = pageSize * i,
                .semaphore = rg->createSemaphore(),
                .value = 0,
            });
        }
        index = -1;
    }

    inline Buffer* storage() { return buffer; }

    Region* next() {
        std::lock_guard g(lock);
        if (++index == 3) index = 0;
        return &regions[index];
    }

   private:
    Buffer* buffer;
    size_t pageSize;
    std::vector<Region> regions;
    std::mutex lock;
    std::atomic<int> index;
};

} // namespace hotfish

#endif // INC_HOTFISH_BUFFERS_HPP