// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

/// @file
/// @brief CPU-side values and named event handlers for Canvas bindings.

#ifndef INC_HOTFISH_PROPERTYBAG_HPP
#define INC_HOTFISH_PROPERTYBAG_HPP

#include <charconv>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace hotfish::canvas {

/// Callback invoked for a named Canvas event.
using EventHandler = std::function<void()>;
/// Callback invoked with a slider's new value in the range zero to one.
using ValueHandler = std::function<void(float)>;
/// Callback invoked with a checkbox's new checked state.
using CheckHandler = std::function<void(bool)>;

namespace detail {
// Runtime writers receive concrete paths such as people[2].address.city.
struct IndexedProperty {
    std::string_view name;
    std::optional<std::size_t> index;
};

inline IndexedProperty indexedProperty(std::string_view part) {
    auto open = part.find('[');
    if (open == part.npos) return {part, {}};
    if (!part.ends_with(']')) throw std::invalid_argument("invalid list index");
    std::size_t index;
    const auto end = part.data() + part.size() - 1;
    auto parsed = std::from_chars(part.data() + open + 1, end, index);
    if (parsed.ec != std::errc{} || parsed.ptr != end) throw std::invalid_argument("invalid list index");
    return {part.substr(0, open), index};
}
} // namespace detail

/// A read-only view of an owned or borrowed binding value. User types can
/// provide property(const T&, string_view), toString(const T&), toFloat(const T&)
/// and toInt(const T&) in their own namespace. Lists can be standard ranges.
class PropertyValue {
public:
    /// Construct an empty value that represents a missing binding.
    PropertyValue() = default;

    /// Store an owned value, forwarding it into type-erased storage.
    template <typename T>
        requires (!std::same_as<std::remove_cvref_t<T>, PropertyValue>)
    explicit PropertyValue(T&& value)
        : impl(std::make_shared<Model<std::decay_t<T>>>(std::forward<T>(value))) {}

    /// Refer to an existing value. Keep it alive for the duration of any lookup or conversion.
    template <typename T>
    static PropertyValue borrow(const T& value) { return PropertyValue(std::cref(value)); }

    /// Check whether the binding value is present.
    explicit operator bool() const { return bool(impl); }

    /// Look up one property name in the wrapped object. Return an empty value if it is absent.
    friend PropertyValue property(const PropertyValue& value, std::string_view name) {
        return value.impl ? value.impl->lookup(name) : PropertyValue{};
    }

    /// Convert a supported value to text. Throw std::invalid_argument for absent or incompatible values.
    friend std::string toString(const PropertyValue& value) {
        return value.require().stringValue();
    }

    /// Convert a numeric value to double using its type's conversion functions.
    friend double toFloat(const PropertyValue& value) {
        return value.require().floatValue();
    }

    /// Convert an integral value to a signed 64-bit integer, rejecting fractional and out-of-range values.
    friend std::int64_t toInt(const PropertyValue& value) {
        return value.require().intValue();
    }

    /// Call a numeric formatter and return the resulting text.
    std::string formatNumber(double number) const { return require().formatNumber(number); }

    /// Return the items of an ordered range as individual property values.
    std::vector<PropertyValue> elements() const { return require().listValues(); }

    /// Look up an event on this item's binding object.
    EventHandler clickHandler(std::string_view name) const { return handler(name, &Interface::click); }
    ValueHandler valueHandler(std::string_view name) const { return handler(name, &Interface::change); }
    CheckHandler booleanHandler(std::string_view name) const { return handler(name, &Interface::check); }

private:
    friend class PropertyBag;

    struct Interface {
        virtual ~Interface() = default;
        virtual EventHandler click(std::string_view name) const = 0;
        virtual ValueHandler change(std::string_view name) const = 0;
        virtual CheckHandler check(std::string_view name) const = 0;
        virtual PropertyValue lookup(std::string_view name) const = 0;
        virtual std::string stringValue() const = 0;
        virtual double floatValue() const = 0;
        virtual std::int64_t intValue() const = 0;
        virtual std::vector<PropertyValue> listValues() const = 0;
        virtual PropertyValue withText(std::string_view path, std::string_view text) const = 0;
        virtual std::string formatNumber(double number) const = 0;
        virtual PropertyValue withNumber(std::string_view path, float number) const = 0;
        virtual PropertyValue withBoolean(std::string_view path, bool checked) const = 0;
    };

    std::shared_ptr<const Interface> impl;

    template <class Handler>
    Handler handler(std::string_view name, Handler (Interface::*lookup)(std::string_view) const) const {
        if (!impl) return {};
        if (auto found = (impl.get()->*lookup)(name)) return found;
        auto dot = name.find('.');
        if (dot == name.npos) return {};
        return property(*this, name.substr(0, dot)).handler(name.substr(dot + 1), lookup);
    }

    const Interface& require() const {
        if (!impl)
            throw std::invalid_argument("missing property");
        return *impl;
    }

    static std::int64_t checkedInteger(long double number) {
        constexpr long double limit = 9223372036854775808.0L;
        if (!(number >= -limit && number < limit) || std::trunc(number) != number)
            throw std::invalid_argument("expected an integer");
        return static_cast<std::int64_t>(number);
    }

    template <typename T> static const T& unwrap(const T& value) { return value; }
    template <typename T> static const T& unwrap(std::reference_wrapper<T> value) {
        return value.get();
    }

    template <typename T>
    struct Model final : Interface {
        T value;
        explicit Model(T value) : value(std::move(value)) {}

        EventHandler click(std::string_view name) const override {
            const auto& object = unwrap(value);
            if constexpr (requires { eventHandler(object, name); }) return eventHandler(object, name);
            return {};
        }
        ValueHandler change(std::string_view name) const override {
            const auto& object = unwrap(value);
            if constexpr (requires { changeHandler(object, name); }) return changeHandler(object, name);
            return {};
        }
        CheckHandler check(std::string_view name) const override {
            const auto& object = unwrap(value);
            if constexpr (requires { checkHandler(object, name); }) return checkHandler(object, name);
            return {};
        }

        PropertyValue lookup(std::string_view name) const override {
            const auto& object = unwrap(value);
            if constexpr (requires { property(object, name); })
                return PropertyValue(property(object, name));
            return {};
        }

        std::string stringValue() const override {
            const auto& object = unwrap(value);
            using Object = std::remove_cvref_t<decltype(object)>;
            if constexpr (requires { std::string(toString(object)); })
                return std::string(toString(object));
            else if constexpr (std::convertible_to<decltype(object), std::string_view>)
                return std::string(std::string_view(object));
            else if constexpr (std::same_as<Object, bool>)
                return object ? "true" : "false";
            else if constexpr (std::is_arithmetic_v<Object>)
                return std::to_string(object);
            throw std::invalid_argument("expected a string");
        }

        double floatValue() const override {
            const auto& object = unwrap(value);
            using Object = std::remove_cvref_t<decltype(object)>;
            if constexpr (requires { static_cast<double>(toFloat(object)); })
                return static_cast<double>(toFloat(object));
            else if constexpr (requires { static_cast<double>(toInt(object)); })
                return static_cast<double>(toInt(object));
            else if constexpr (std::is_arithmetic_v<Object>)
                return static_cast<double>(object);
            throw std::invalid_argument("expected a number");
        }

        std::int64_t intValue() const override {
            const auto& object = unwrap(value);
            using Object = std::remove_cvref_t<decltype(object)>;
            if constexpr (requires { static_cast<long double>(toInt(object)); })
                return checkedInteger(static_cast<long double>(toInt(object)));
            else if constexpr (std::is_integral_v<Object>) {
                if constexpr (std::is_unsigned_v<Object>)
                    if (object > std::numeric_limits<std::int64_t>::max())
                        throw std::invalid_argument("integer is out of range");
                return static_cast<std::int64_t>(object);
            } else
                return checkedInteger(floatValue());
        }

        std::vector<PropertyValue> listValues() const override {
            const auto& object = unwrap(value);
            if constexpr (std::ranges::input_range<decltype(object)> &&
                          !std::convertible_to<decltype(object), std::string_view>) {
                std::vector<PropertyValue> result;
                if constexpr (std::ranges::sized_range<decltype(object)>)
                    result.reserve(std::ranges::size(object));
                for (const auto& item : object)
                    result.emplace_back(item);
                return result;
            }
            throw std::invalid_argument("expected an ordered list");
        }

        PropertyValue withText(std::string_view path, std::string_view text) const override {
            if constexpr (std::copy_constructible<T> && requires(T& object) { setProperty(object, path, text); }) {
                auto copy = value;
                setProperty(copy, path, text);
                return PropertyValue(std::move(copy));
            }
            throw std::invalid_argument("expected a writable parent property");
        }

        std::string formatNumber(double number) const override {
            const auto& object = unwrap(value);
            if constexpr (requires { std::string(object(number)); })
                return std::string(object(number));
            throw std::invalid_argument("expected a formatter function returning text");
        }

        PropertyValue withNumber(std::string_view path, float number) const override {
            if constexpr (std::copy_constructible<T> && requires(T& object) { setProperty(object, path, number); }) {
                auto copy = value;
                setProperty(copy, path, number);
                return PropertyValue(std::move(copy));
            }
            throw std::invalid_argument("expected a writable numeric parent property");
        }

        PropertyValue withBoolean(std::string_view path, bool checked) const override {
            if constexpr (std::copy_constructible<T> && requires(T& object) { setBooleanProperty(object, path, checked); }) {
                auto copy = value;
                setBooleanProperty(copy, path, checked);
                return PropertyValue(std::move(copy));
            }
            throw std::invalid_argument("expected a writable Boolean parent property");
        }
    };
};

/// An owning, CPU-side dictionary for Canvas values and named event handlers.
class PropertyBag {
public:
    /// Insert or replace one property and return this bag for chained assignments.
    template <typename T>
    PropertyBag& set(std::string_view name, T&& value) {
        if constexpr (std::convertible_to<T, std::string_view>)
            properties.insert_or_assign(std::string(name),
                                        PropertyValue(std::string(std::forward<T>(value))));
        else
            properties.insert_or_assign(std::string(name), PropertyValue(std::forward<T>(value)));
        return *this;
    }

    /// Insert or replace a named callback and return this bag for chained assignments.
    PropertyBag& setEventHandler(std::string_view name, EventHandler handler) {
        handlers.insert_or_assign(std::string(name), std::move(handler));
        return *this;
    }

    /// Register a callback for a named slider movement event.
    PropertyBag& setEventHandler(std::string_view name, ValueHandler handler) {
        valueHandlers.insert_or_assign(std::string(name), std::move(handler));
        return *this;
    }

    /// Register a callback for a named checkbox change event.
    PropertyBag& setCheckHandler(std::string_view name, CheckHandler handler) {
        checkHandlers.insert_or_assign(std::string(name), std::move(handler));
        return *this;
    }

    /// Look up one property name, returning an empty value if it is absent.
    friend PropertyValue property(const PropertyBag& bag, std::string_view name) {
        auto it = bag.properties.find(name);
        return it == bag.properties.end() ? PropertyValue{} : it->second;
    }

    /// Get a copy of a named callback, or an empty callback if it is absent.
    friend EventHandler eventHandler(const PropertyBag& bag, std::string_view name) {
        auto it = bag.handlers.find(name);
        return it == bag.handlers.end() ? EventHandler{} : it->second;
    }

    /// Look up a slider movement callback by name.
    friend ValueHandler changeHandler(const PropertyBag& bag, std::string_view name) {
        auto it = bag.valueHandlers.find(name);
        return it == bag.valueHandlers.end() ? ValueHandler{} : it->second;
    }

    /// Look up a checkbox change callback by name.
    friend CheckHandler checkHandler(const PropertyBag& bag, std::string_view name) {
        auto it = bag.checkHandlers.find(name);
        return it == bag.checkHandlers.end() ? CheckHandler{} : it->second;
    }

    /// Write a string to a binding path. Intermediate properties must already exist and be writable.
    friend void setProperty(PropertyBag& bag, std::string_view path, std::string_view text) {
        bag.write(path, text);
    }

    /// Write a number to a binding path. Intermediate properties must already exist and be writable.
    friend void setProperty(PropertyBag& bag, std::string_view path, float value) {
        bag.write(path, value);
    }

    /// Write a Boolean to a binding path. Intermediate properties must already exist and be writable.
    friend void setBooleanProperty(PropertyBag& bag, std::string_view path, bool value) {
        bag.write(path, value);
    }

private:
    template <typename Value>
    void write(std::string_view path, Value value) {
        auto dot = path.find('.');
        if (dot == path.npos) {
            set(path, value);
            return;
        }
        const auto [name, index] = detail::indexedProperty(path.substr(0, dot));
        auto parent = properties.find(name);
        if (parent == properties.end())
            throw std::invalid_argument("missing parent property '" + std::string(name) + "'");
        const auto child = path.substr(dot + 1);
        auto update = [&](const PropertyValue& item) {
            if constexpr (std::same_as<Value, bool>) return item.require().withBoolean(child, value);
            else if constexpr (std::same_as<Value, float>) return item.require().withNumber(child, value);
            else return item.require().withText(child, value);
        };
        if (index) {
            auto items = parent->second.elements();
            items.at(*index) = update(items.at(*index));
            parent->second = PropertyValue(std::move(items));
        } else {
            parent->second = update(parent->second);
        }
    }

    std::map<std::string, PropertyValue, std::less<>> properties;
    std::map<std::string, EventHandler, std::less<>> handlers;
    std::map<std::string, ValueHandler, std::less<>> valueHandlers;
    std::map<std::string, CheckHandler, std::less<>> checkHandlers;
};

} // namespace hotfish::canvas

#endif
