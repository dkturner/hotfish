// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

/// @file
/// @brief Producer-consumer queues and worker pools for asynchronous CPU work.

#ifndef INC_HOTFISH_THREADING_HPP
#define INC_HOTFISH_THREADING_HPP

#ifdef DEBUG_THREADS
#include <iostream>
#include <fstream>
#include <sstream>
#include <chrono>
#endif

#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>

namespace hotfish {

#ifndef DEBUG_THREADS
/// Discard queue diagnostics when thread debugging is disabled.
inline void dlog(std::string_view message) {}
#else
inline void dlog(std::string_view message) {
    static thread_local std::ofstream dout_;

    if (!dout_.is_open()) {
        std::stringstream ss;
        ss << "threading-" << std::this_thread::get_id() << ".log";
        dout_.open(ss.str());
    }
    auto t = std::chrono::high_resolution_clock::now();
    dout_ << std::this_thread::get_id() << ":" << t << ": " << message << std::endl;
}
#endif

/// @brief A producer-consumer queue
///
/// 
///
/// @tparam T type of object in the queue
template <typename T>
class ProducerConsumerQueue {
public:
    /// @brief Construct with explicit capacity
    /// @param capacity Maximum number of items in the queue, or zero for unbounded
    explicit ProducerConsumerQueue(size_t capacity = 0) : capacity_(capacity) {}

    ProducerConsumerQueue(const ProducerConsumerQueue&) = delete;
    ProducerConsumerQueue& operator=(const ProducerConsumerQueue&) = delete;

    // ---- Producers ----

    /// @brief Blocking push: waits until space is available or queue is closed.
    /// @returns `false` if the queue is closed (item not enqueued).
    bool push(T item) {
        dlog("begin push PCQ#" + std::to_string(size_t(static_cast<void*>(this))));
        std::unique_lock<std::mutex> lk(m_);
        dlog("mutex acquired");
        cv_not_full_.wait(lk, [&] {
            dlog("push wait: q=" + std::to_string(q_.size()) + " in_flight=" + std::to_string(in_flight_));
            return closed_ || capacity_ == 0 || q_.size() < capacity_;
        });
        dlog("exited cv");
        if (closed_) return false;
        dlog("enqueuing");
        q_.push_back(std::move(item));
        lk.unlock();
        dlog("cv_not_empty_.notify_one()");
        cv_not_empty_.notify_one();
        return true;
    }

    /// @brief Non-blocking try_push: returns false if full or closed.
    /// @returns `true` if the item was pushed; `false` if the queue was full or closed
    bool tryPush(T item) {
        std::lock_guard<std::mutex> lk(m_);
        if (closed_) return false;
        if (capacity_ != 0 && q_.size() >= capacity_) return false;
        q_.push_back(std::move(item));
        cv_not_empty_.notify_one();
        return true;
    }

    /// @brief Close the queue, preventing further items from being added
    ///
    /// Note that this does not stop the processing of items currently in the queue.
    void close() {
        dlog("close() called PCQ#" + std::to_string(size_t(static_cast<void*>(this))));
        std::lock_guard<std::mutex> lk(m_);
        dlog("acquired mutex");
        closed_ = true;
        cv_not_empty_.notify_all();
        cv_not_full_.notify_all();
    }

    // ---- Consumers ----

    /// @brief RAII work guard to ensure items are dequeued correctly
    class WorkGuard {
        friend class ProducerConsumerQueue;
        WorkGuard() = default;
        template <typename U>
        WorkGuard(ProducerConsumerQueue* q, U&& item) : q_(q), item_(std::forward<U>(item)) {}

    public:
        /// Mark the acquired work complete when the guard leaves scope.
        ~WorkGuard() { reset(); }
        WorkGuard(const WorkGuard&) = delete;
        WorkGuard& operator=(const WorkGuard&) = delete;
        /// @brief Move constructor
        WorkGuard(WorkGuard&& o) noexcept : q_(o.q_) { o.q_ = nullptr; }
        /// @brief Assignment operator
        WorkGuard& operator=(WorkGuard&& o) noexcept {
            if (this != &o) {
                reset();
                q_ = o.q_;
                o.q_ = nullptr;
            }
            return *this;
        }
        /// @brief Reset the guard, releasing the item
        void reset() {
            if (q_) {
                q_->item_done();
                q_ = nullptr;
                item_ = {};
            }
        }
        /// @brief Get the item from the queue
        T& item() { return item_; }
        /// @brief Get the item from the queue
        const T& item() const { return item_; }
        /// @brief `true` if a valid item is held
        operator bool() const { return q_ != nullptr; }

    private:
        ProducerConsumerQueue* q_ = nullptr;
        T item_ = {};
    };

    /// @brief Wait for an item and pop it from the queue
    /// @return A `WorkGuard` that evaluates to `true` if an item was retrieved; `false` if the queue is finished
    WorkGuard waitPop() {
        dlog("begin waitPop() PCQ#" + std::to_string(size_t(static_cast<void*>(this))));
        std::unique_lock<std::mutex> lk(m_);
        dlog("acquired mutex");
        cv_not_empty_.wait(lk, [&] { dlog("testing cv"); return !q_.empty() || closed_; });
        dlog("exited cv");
        if (q_.empty()) return WorkGuard();
        dlog("popped item");
        T out = std::move(q_.front());
        q_.pop_front();
        ++in_flight_;
        cv_not_full_.notify_one();  // signal producers that space is free
        dlog("pop done: q=" + std::to_string(q_.size()) + " in_flight=" + std::to_string(in_flight_));
        return WorkGuard(this, out);
    }

    /// @brief Try to fetch an item from the queue
    /// @return A `WorkGuard` that evaluates to `true` if an item was retrieved; `false` if the queue is empty or finished
    WorkGuard tryPop() {
        std::lock_guard<std::mutex> lk(m_);
        if (q_.empty()) return WorkGuard();
        T out = std::move(q_.front());
        q_.pop_front();
        ++in_flight_;
        cv_not_full_.notify_one();
        return WorkGuard(this, out);
    }

    /// @brief Whether the queue is closed to new items
    bool isClosed() const {
        dlog("begin isClosed() PCQ#" + std::to_string(size_t(static_cast<const void*>(this))));
        std::lock_guard<std::mutex> lk(m_);
        dlog("acquired mutex");
        return closed_;
    }

    /// @brief Whether the queue is finished (closed and empty)
    bool isFinished() const {
        dlog("begin isFinished() PCQ#" + std::to_string(size_t(static_cast<void*>(this))));
        std::lock_guard<std::mutex> lk(m_);
        dlog("acquired mutex");
        return closed_ && q_.empty() && in_flight_ == 0;
    }

    /// @brief Wait until the queue is finished
    void waitUntilFinished() {
        dlog("begin wait finished PCQ#" + std::to_string(size_t(static_cast<void*>(this))));
        std::unique_lock<std::mutex> lk(drain_m_);
        dlog("acquired drain mutex");
        cv_drained_.wait(lk, [&] {
            dlog("testing condition");
            std::lock_guard<std::mutex> qlk(m_);
            dlog("acquired main mutex");
            return closed_ && q_.empty() && in_flight_ == 0;
        });
        dlog("exited cv");
    }

    /// @brief Wait until the queue is idle (empty and no items in flight)
    ///
    /// Unlike waitUntilFinished(), this does *not* require the queue to be closed.
    /// This is useful for barriers such as WorkerPool::sync().
    void waitUntilIdle() {
        dlog("begin wait idle PCQ#" + std::to_string(size_t(static_cast<void*>(this))));
        std::unique_lock<std::mutex> lk(drain_m_);
        dlog("acquired drain mutex");
        cv_drained_.wait(lk, [&] {
            dlog("testing idle condition");
            std::lock_guard<std::mutex> qlk(m_);
            dlog("acquired main mutex");
            return q_.empty() && in_flight_ == 0;
        });
        dlog("exited idle cv");
    }

private:
    mutable std::mutex m_;
    mutable std::mutex drain_m_;
    std::condition_variable cv_not_empty_;
    std::condition_variable cv_not_full_;
    std::condition_variable cv_drained_;

    std::deque<T> q_;
    const size_t capacity_;  // 0 = unbounded
    bool closed_ = false;
    size_t in_flight_ = 0;

    /// @brief Signal completion of an item
    void item_done() {
        dlog("begin item_done() PCQ#" + std::to_string(size_t(static_cast<void*>(this))));
        bool drained = false;
        {
            std::lock_guard<std::mutex> lk(m_);
            dlog("acquired mutex");
            if (in_flight_ == 0) {
                dlog("nothing in flight!");
                throw std::logic_error("item_done called too many times");
            }
            --in_flight_;
            cv_not_full_.notify_one();
            if (q_.empty() && in_flight_ == 0) {
                dlog("item_done: in_flight_ now " + std::to_string(in_flight_));
                drained = true;
            }
        }
        if (drained) {
            std::lock_guard<std::mutex> dlk(drain_m_);
            dlog("acquired drain mutex");
            cv_drained_.notify_all();
        }
    }
};

/// @brief A pool of workers
class WorkerPool {
public:
    /// @brief Construct a pool, optionally specifying the number of workers
    /// @param maxWorkers The number of workers, or zero for a default pool size
    WorkerPool(int maxWorkers = 0) 
        : nwork_(maxWorkers <= 0 ? std::thread::hardware_concurrency() : maxWorkers),
          q_(nwork_ * 2) {
        thr_.reserve(nwork_);
        dlog("WorkerPool constructor");
        for (int i = 0; i < nwork_; ++i)
            thr_.emplace_back(std::thread(do_work, this));
        dlog("WorkerPool threads started");
    }

    /// Stop the worker pool and join its threads before releasing their storage.
    ~WorkerPool() {
        dlog("WorkerPool destructor");
        q_.close();
        dlog("WorkerPool destructor: closed");
        q_.waitUntilFinished();
        dlog("WorkerPool destructor: finished");
        for (auto& t : thr_) t.join();
        dlog("WorkerPool destructor: joined");
    }

    /// @brief Run a task in the worker pool
    /// @tparam Fn Function type
    /// @tparam ...Args Argument types
    /// @tparam Args Types of arguments to `f`
    /// @param f Function to run
    /// @param ...args Arguments to `f`
    template <typename Fn, typename... Args>
    void run(Fn f, Args&&... args) {
        dlog("WorkerPool::run()");
        if (q_.isClosed())
            throw std::logic_error("thread pool is closed");
        auto task = std::bind(std::forward<Fn>(f), std::forward<Args>(args)...);
        dlog("WorkerPool::run() - enqueuing");
        q_.push([task = std::move(task)]() mutable { task(); });
    }

    /// @brief Transform a sequence in parallel
    ///
    /// This is equivalent to std::transform, except that the invocations of `transform`
    /// will be in parallel, and no guarantee is made about the order of outputs. However,
    /// it is guaranteed that the output iterator will be accessed in a single-threaded
    /// fashion, so it need not be reentrant.
    ///
    /// @tparam InputIt Input iterator
    /// @tparam OutputIt Output iterator
    /// @tparam Transform Transform function
    /// @param begin Start of the inputs
    /// @param end End of the inputs
    /// @param out Output iterator
    /// @param transform Transform function
    template <typename InputIt, typename OutputIt, typename Transform>
    void transform(InputIt begin, InputIt end, OutputIt out, Transform transform = Transform {}) {
        using InRef = decltype(*begin);
        using TValue = std::decay_t<decltype(transform(std::declval<InRef>()))>;
        const auto n = std::distance(begin, end);
        auto r = std::make_shared<ProducerConsumerQueue<TValue>>(0);
        dlog("WorkerPool::transform() - result queue is at " + std::to_string(size_t(static_cast<void*>(r.get()))));
        auto enq = std::thread([this, begin, end, r, transform]() mutable {
            dlog("Dedicated thread to enqueue transform tasks");
            for (auto it = begin; it != end; ++it) {
                dlog("launching task");
                run([it, r, transform]() {
                    dlog("transforming item");
                    auto val = transform(*it);
                    dlog("pushing to queue");
                    r->push(std::move(val));
                });
            }
            dlog("Exiting dedicated thread");
        });
        for (std::ptrdiff_t i = 0; i < n; ++ i) {
            dlog("waiting for item");
            auto g = r->waitPop();
            if (g) {
                dlog("storing item");
                *out++ = std::move(g.item());
                g.reset();
            }
        }
        r->close();
        enq.join();
        r->waitUntilFinished();
        dlog("finished transform()");
    }

    /// @brief Synchronize the pool: waits until all workers are idle
    ///
    /// This method must be called from the thread that dispatches tasks to the pool.
    void sync() {
        q_.waitUntilIdle();
        dlog("WorkerPool::sync() - idle");
    }

private:
    int nwork_;
    std::vector<std::thread> thr_;
    ProducerConsumerQueue<std::function<void()>> q_;

    static void do_work(WorkerPool* pool) {
        while (auto g = pool->q_.waitPop()) {
            try {
                g.item()();
            } catch(const std::exception& err) {
                dlog("Exception:");
                dlog(err.what());
            } catch (...) {
                dlog("Non-standard exception processing item");
            }
            g.reset();
        }
    }
};

} // namespace hotfish

#endif // INC_HOTFISH_THREADING_HPP