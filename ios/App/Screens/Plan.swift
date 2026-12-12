import AuscultKit
import SwiftUI
import UserNotifications

/// The plan after a check: how soon, whom to see, which tests and why. The doctor's part of the conversation, drawn from codes
/// (the assistant proposes, the server's rules make sure nothing needed is missing).
struct PlanCard: View {
    @Environment(Router.self) private var router
    @Environment(\.openURL) private var openURL
    let plan: Plan
    @State var reminded: Date? = nil              // not private: the card is built from another file
    @State var reminderProblem: String? = nil

    var body: some View {
        let tone = Palette.tone(Texts.urgencyTone(plan.urgency))
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 8) {
                Image(systemName: "list.clipboard").font(.system(size: 13, weight: .semibold)).foregroundStyle(tone)
                Text("Что делать дальше · \(plan.person)").kicker().lineLimit(1)
            }
            PlanContent(plan: plan).padding(.top, 12)
            if plan.urgency == "now" {
                Button { openURL(.phone("103")) } label: { Label("Позвонить 103", systemImage: "phone.fill") }
                    .buttonStyle(FilledButton(color: Palette.urgent)).padding(.top, 16)
            } else {
                HStack(spacing: 8) {
                    if let q = Texts.mapsQuery(plan), let url = Reminders.maps(q) {
                        Button { openURL(url) } label: { Label("Найти рядом", systemImage: "mappin.and.ellipse") }
                    }
                    if let r = Texts.reminder(plan) {
                        Button { Task { await remind(r) } } label: {
                            Label(reminded.map { "Напомню \(Reminders.day($0))" } ?? "Напомнить", systemImage: reminded == nil ? "bell" : "bell.badge.fill")
                        }
                        .disabled(reminded != nil)
                    }
                }
                .buttonStyle(GhostButton())
                .padding(.top, 16)
                if let reminderProblem {
                    Text(reminderProblem).font(Typo.sans(12)).foregroundStyle(Palette.signs).padding(.top, 6)
                }
                if let id = plan.resultId {
                    Button { router.path.append(.report(id)) } label: { Label("Отчёт для врача", systemImage: "doc.text") }
                        .buttonStyle(GhostButton()).padding(.top, 8)
                }
            }
            Text("План составил ИИ-помощник по ответу модели и вашим словам, с проверкой по медицинским правилам. Это не назначение: обсудите его с врачом.")
                .font(Typo.sans(12)).foregroundStyle(Palette.ink3).fixedSize(horizontal: false, vertical: true).padding(.top, 14)
        }
        .padding(20)
        .background(Palette.card)
        .overlay(alignment: .top) { Rectangle().fill(tone.opacity(0.85)).frame(height: 4) }
        .clipShape(RoundedRectangle(cornerRadius: 24, style: .continuous))
        .shadow(color: Palette.shadow.opacity(0.08), radius: 12, y: 6)
        .padding(.top, 4)
        .accessibilityElement(children: .contain)
        .task { reminded = await Reminders.scheduled(id: reminderId) }
        .sensoryFeedback(.success, trigger: reminded)
    }

    private var reminderId: String { "plan-" + (plan.resultId ?? plan.personId ?? plan.person) }

    private func remind(_ r: Texts.Reminder) async {
        reminderProblem = nil
        if let when = await Reminders.schedule(r, id: reminderId) {
            reminded = when
        } else {
            reminderProblem = "Не получилось поставить напоминание: разрешите уведомления для Tyńda в Настройках."
        }
    }
}

/// A local reminder to book the visit the plan asks for, and the search for the doctor in Maps. Nothing leaves the phone.
enum Reminders {
    static func schedule(_ r: Texts.Reminder, id: String) async -> Date? {
        let center = UNUserNotificationCenter.current()
        guard (try? await center.requestAuthorization(options: [.alert, .sound])) == true else { return nil }
        let cal = Calendar.current
        let day = cal.date(byAdding: .day, value: r.afterDays, to: Date()) ?? Date()
        let when = cal.date(bySettingHour: 10, minute: 0, second: 0, of: day) ?? day
        let content = UNMutableNotificationContent()
        content.title = r.title
        content.body = r.body
        content.sound = .default
        let trigger = UNCalendarNotificationTrigger(dateMatching: cal.dateComponents([.year, .month, .day, .hour, .minute], from: when), repeats: false)
        do {
            try await center.add(UNNotificationRequest(identifier: id, content: content, trigger: trigger))
            return when
        } catch {
            return nil
        }
    }

    /// The time of a reminder already set for this plan, so the card shows it after the app was closed.
    static func scheduled(id: String) async -> Date? {
        let pending = await UNUserNotificationCenter.current().pendingNotificationRequests()
        guard let t = pending.first(where: { $0.identifier == id })?.trigger as? UNCalendarNotificationTrigger else { return nil }
        return t.nextTriggerDate()
    }

    static func maps(_ query: String) -> URL? {
        URL(string: "https://maps.apple.com/?q=" + (query.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) ?? ""))
    }

    static func day(_ d: Date) -> String {
        let f = DateFormatter()
        f.locale = Locale(identifier: "ru_RU")
        f.dateFormat = "d MMMM"
        return f.string(from: d)
    }
}

/// When, whom, which tests: shared by the chat card, the result screen and (as text) the report.
struct PlanContent: View {
    let plan: Plan

    var body: some View {
        let tone = Palette.tone(Texts.urgencyTone(plan.urgency))
        VStack(alignment: .leading, spacing: 0) {
            fact(icon: "calendar", tint: tone, label: "Когда", value: Texts.urgency(plan.urgency).title, big: true)
            Divider1().padding(.vertical, 10)
            fact(icon: "stethoscope", tint: Palette.brand, label: "К кому", value: Texts.specialist(plan.specialist), big: false)
            if !plan.tests.isEmpty {
                Text("Обследования").kicker().padding(.top, 16).padding(.bottom, 4)
                ForEach(Array(plan.tests.enumerated()), id: \.offset) { i, t in
                    HStack(alignment: .top, spacing: 12) {
                        Text("\(i + 1)").font(Typo.mono(12)).foregroundStyle(Palette.brand)
                            .frame(width: 24, height: 24).background(Palette.brandSoft, in: Circle())
                        VStack(alignment: .leading, spacing: 2) {
                            Text(Texts.test(t.code)).font(Typo.sans(15, .semibold)).foregroundStyle(Palette.ink)
                            Text(t.why).font(Typo.sans(13)).foregroundStyle(Palette.ink3).fixedSize(horizontal: false, vertical: true)
                        }
                    }
                    .padding(.vertical, 6)
                    .accessibilityElement(children: .combine)
                }
            }
            if !plan.summary.isEmpty {
                HStack(alignment: .top, spacing: 10) {
                    Rectangle().fill(tone.opacity(0.5)).frame(width: 3)
                    Text(plan.summary).font(Typo.sans(14)).foregroundStyle(Palette.ink2).fixedSize(horizontal: false, vertical: true)
                }
                .padding(.top, 12)
            }
        }
    }

    private func fact(icon: String, tint: Color, label: String, value: String, big: Bool) -> some View {
        HStack(spacing: 12) {
            Image(systemName: icon).font(.system(size: 16, weight: .medium)).foregroundStyle(tint)
                .frame(width: 36, height: 36).background(tint.opacity(0.1), in: RoundedRectangle(cornerRadius: 11, style: .continuous))
            VStack(alignment: .leading, spacing: 1) {
                Text(label).font(Typo.sans(12)).foregroundStyle(Palette.ink3)
                Text(value).font(big ? Typo.serif(20) : Typo.sans(16, .semibold)).foregroundStyle(Palette.ink)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .accessibilityElement(children: .combine)
    }
}
