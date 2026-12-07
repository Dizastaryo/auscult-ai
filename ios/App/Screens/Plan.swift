import AuscultKit
import SwiftUI

/// The plan after a check: how soon, whom to see, which tests and why. The doctor's part of the conversation, drawn from codes
/// (the assistant proposes, the server's rules make sure nothing needed is missing).
struct PlanCard: View {
    @Environment(Router.self) private var router
    @Environment(\.openURL) private var openURL
    let plan: Plan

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
            } else if let id = plan.resultId {
                Button { router.path.append(.report(id)) } label: { Label("Отчёт для врача", systemImage: "doc.text") }
                    .buttonStyle(GhostButton()).padding(.top, 16)
            }
            Text("План составил ИИ-помощник по ответу модели и вашим словам, с проверкой по медицинским правилам. Это не назначение: обсудите его с врачом.")
                .font(Typo.sans(12)).foregroundStyle(Palette.ink3).fixedSize(horizontal: false, vertical: true).padding(.top, 14)
        }
        .padding(20)
        .background(Palette.card)
        .overlay(alignment: .top) { Rectangle().fill(tone.opacity(0.85)).frame(height: 4) }
        .clipShape(RoundedRectangle(cornerRadius: 24, style: .continuous))
        .shadow(color: Color(red: 0.31, green: 0.16, blue: 0.12).opacity(0.08), radius: 12, y: 6)
        .padding(.top, 4)
        .accessibilityElement(children: .contain)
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
