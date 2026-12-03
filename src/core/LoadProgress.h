// Progress of a long scene load: written by the loading thread(s), read by the UI thread.
//
// The progress bar is split into consecutive stages.  Each stage owns a slice
// [begin, end] of the bar (0..1) and reports how far it is through that slice, plus a
// line of detail ("prim 1200 / 21456: /root/Kitchen/...").  Everything is behind one
// mutex, so updates may come from any thread; callers in tight loops should throttle
// with due().
#pragma once

#include <algorithm>
#include <chrono>
#include <mutex>
#include <string>

namespace gpt {

class LoadProgress {
public:
    using Clock = std::chrono::steady_clock;

    struct Snapshot {
        std::string title;         // current stage ("Parsing the USD file")
        std::string detail;        // what it is working on right now (may be empty)
        float       overall = 0;   // 0..1 for the whole load
        float       stage   = 0;   // 0..1 within the current stage
        double      elapsed = 0;   // seconds since the load started
        double      stageElapsed = 0;
    };

    // Starts a new stage covering [begin, end] of the bar.
    void stage(const std::string& title, float begin, float end) {
        std::lock_guard<std::mutex> lock(m_);
        title_      = title;
        detail_.clear();
        begin_      = std::clamp(begin, 0.0f, 1.0f);
        end_        = std::clamp(std::max(begin, end), begin_, 1.0f);
        frac_       = 0.0f;
        stageStart_ = Clock::now();
    }

    // Progress within the current stage (never goes backwards) and its detail line.
    void update(float fraction, const std::string& detail) {
        std::lock_guard<std::mutex> lock(m_);
        frac_   = std::max(frac_, std::clamp(fraction, 0.0f, 1.0f));
        detail_ = detail;
    }
    void update(float fraction) {
        std::lock_guard<std::mutex> lock(m_);
        frac_ = std::max(frac_, std::clamp(fraction, 0.0f, 1.0f));
    }
    void setDetail(const std::string& detail) {
        std::lock_guard<std::mutex> lock(m_);
        detail_ = detail;
    }

    // True at most every `ms` milliseconds: lets hot loops skip formatting detail strings.
    bool due(int ms = 30) {
        std::lock_guard<std::mutex> lock(m_);
        const auto now = Clock::now();
        if (now - lastDue_ < std::chrono::milliseconds(ms)) return false;
        lastDue_ = now;
        return true;
    }

    Snapshot snapshot() const {
        std::lock_guard<std::mutex> lock(m_);
        Snapshot s;
        s.title        = title_;
        s.detail       = detail_;
        s.stage        = frac_;
        s.overall      = begin_ + (end_ - begin_) * frac_;
        const auto now = Clock::now();
        s.elapsed      = std::chrono::duration<double>(now - start_).count();
        s.stageElapsed = std::chrono::duration<double>(now - stageStart_).count();
        return s;
    }

private:
    mutable std::mutex m_;
    std::string        title_, detail_;
    float              begin_ = 0.0f, end_ = 0.0f, frac_ = 0.0f;
    Clock::time_point  start_ = Clock::now(), stageStart_ = start_, lastDue_{};
};

}  // namespace gpt
